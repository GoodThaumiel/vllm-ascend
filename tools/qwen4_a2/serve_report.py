# SPDX-License-Identifier: Apache-2.0
"""Offline report for Qwen4 MRV2 HTTP serving. Only --export imports torch_npu."""

import argparse
import csv
import html
import json
import math
import os
from collections import defaultdict
from functools import partial
from pathlib import Path
from statistics import mean, median

import b4_engine_report as engine_report
import b4_profile_check as check
import b4_step_gaps as gaps
import serve_trace as tr


def read(path):
    return json.loads(path.read_bytes())


def stats(xs):
    values = sorted(xs)
    return dict(mean_ms=mean(values), p50_ms=median(values), p95_ms=values[math.ceil(0.95 * len(values)) - 1])


def groups(rows, *keys):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in keys)].append(row)
    return out


def save(folder, name, rows):
    if not rows:
        (folder / f"{name}.csv").unlink(missing_ok=True)
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def events(c, wave, rank, record):
    by_step = groups(record["parts"], "step")
    for b in record["batches"]:
        parts = by_step[b["step"],]
        row = dict(c=c, wave=wave, rank=rank, **b)
        for p in parts:
            name = p["part"]
            for col, value in ((name + "_ms", p["event_ms"]), (name + "_host_ms", (p["end_ns"] - p["start_ns"]) / 1e6)):
                row[col] = row.get(col, 0) + value
        start = next(p for p in parts if p["part"] == "execute")
        end = next(p for p in parts if p["part"] == "sample_tokens")
        row["worker_ms"] = end["offset_ms"] + end["event_ms"] - start["offset_ms"]
        row["between_ms"] = row["worker_ms"] - row["execute_ms"] - row["sample_tokens_ms"]
        row["worker_host_ms"] = (end["end_ns"] - start["start_ns"]) / 1e6
        yield row


def phases(rows):
    for (c, rank, phase, route), g in groups(rows, "c", "rank", "phase", "route").items():
        row = dict(
            c=c,
            rank=rank,
            phase=phase,
            route=route,
            steps=len(g),
            mean_n=mean(x["n"] for x in g),
            mean_rows=mean(x["actual"] for x in g),
            mean_pad=mean(x["padded"] for x in g),
            **stats(x["worker_ms"] for x in g),
        )
        for k in sorted({key for x in g for key in x if key.endswith("_ms")}):
            row[k] = mean(x[k] for x in g if k in x)
        yield row


def api_rows(c, r, record, apis):
    batches = {b["step"]: b for b in record["batches"]}
    scopes = [(p["start_ns"], p["end_ns"], p["step"], p["part"]) for p in record["parts"] if p["step"] in batches]
    starts = {step: a for a, _, step, name in scopes if name == "execute"}
    scopes.extend(
        (b, starts[step + 1], step, "to_next_step")
        for _, b, step, name in list(scopes)
        if name == "sample_tokens" and step + 1 in starts and b < starts[step + 1]
    )
    scopes.sort()
    buckets = defaultdict(list)
    active = []
    cursor = 0
    for ts, d, name in apis:
        while cursor < len(scopes) and scopes[cursor][0] <= ts:
            active.append(scopes[cursor])
            cursor += 1
        active = [p for p in active if p[1] > ts]
        if active:
            _, _, i, part = min(active, key=lambda p: p[1] - p[0])
            buckets[i, part, name].append(d)
    for (i, part, name), ds in buckets.items():
        yield dict(
            c=c, rank=r, **batches[i], part=part, api=name, calls=len(ds), sum_ms=sum(ds) / 1e6, max_us=max(ds) / 1e3
        )


def reduction(rows):
    result = dict(calls=len(rows), ar_calls=sum(x["ar_index"] is not None for x in rows))
    for name in ("wait", "transit", "synchronization", "idle"):
        key = name + "_ms"
        values = [x[key] for x in rows if x[key] is not None]
        result[name + "_matched"] = len(values)
        result[key] = sum(values) if values else None
    early = [x for x in rows if x["ar_index"] in (1, 2)]
    for key in ("wait_ms", "transit_ms"):
        result["first_two_ar_" + key] = (
            sum(x[key] for x in early) if len(early) == 2 and all(x[key] is not None for x in early) else None
        )
    return result


def details(c, trace, record, apis, segments, err):
    rank = record["rank"]
    batches = {b["step"]: b for b in record["batches"]}
    tables = defaultdict(list)
    tables["runtime"].extend(api_rows(c, rank, record, apis))
    for step, key, span, items in segments:
        row = dict(c=c, rank=rank, **batches[step], scope=key)
        comm = list(tr.links(items))
        tables["communication"].extend({**row, **link} for link in comm)
        tables["operators"].extend({**row, **op} for op in tr.operators(items))
        tables["segments"].append(dict(**row, **span, **reduction(comm), alignment_error_us=err))
    for name, rows in tables.items():
        trace[name].extend(rows)


def aggregate(rows):
    result = []
    for (c, phase, scope), g in groups(rows, "c", "phase", "scope").items():
        # Average all ranks for the same set of actual steps. Never sum ranks as wall time.
        row = dict(c=c, phase=phase, scope=scope, steps=len({x["step"] for x in g}))
        for k in (
            "span_ms",
            "compute_only_ms",
            "comm_only_ms",
            "overlap_ms",
            "uncovered_ms",
            "wait_ms",
            "transit_ms",
            "first_two_ar_wait_ms",
            "first_two_ar_transit_ms",
        ):
            vals = [x[k] for x in g if x[k] is not None]
            row[k] = mean(vals) if vals else None
        row["matched_wait"] = sum(x["wait_matched"] for x in g)
        row["matched_transit"] = sum(x["transit_matched"] for x in g)
        row["collectives"] = sum(x["calls"] for x in g)
        result.append(row)
    return result


def rank_summary(rows):
    result = []
    for (rank,), subset in groups(rows, "rank").items():
        result.extend(dict(rank=rank, **x) for x in aggregate([r for r in subset if r["scope"] == "target"]))
    return result


def hotspots(rows, field):
    out = []
    for (c, phase, scope), g in groups(rows, "c", "phase", "scope" if field == "op" else "part").items():
        sums = []
        for (name,), vals in groups(g, field).items():
            calls = sum(x["calls"] for x in vals)
            cost = sum(x["sum_ms"] for x in vals)
            sums.append(
                dict(c=c, phase=phase, scope=scope, name=name, calls=calls, sum_ms=cost, mean_us=1000 * cost / calls)
            )
        out.extend(sorted(sums, key=lambda x: -x["sum_ms"])[:8])
    return out


def page(key):
    def fmt(v):
        return "—" if v is None else f"{v:.4f}" if isinstance(v, float) else html.escape(str(v))

    def table(rows, fields):
        if not rows:
            return "<p>无可用样本</p>"
        head = "".join(f"<th>{html.escape(k)}</th>" for k in fields)
        body = "".join("<tr>" + "".join(f"<td>{fmt(x.get(k))}</td>" for k in fields) + "</tr>" for x in rows)
        return f"<div><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"

    parts = [
        """<!doctype html><html lang="zh"><meta charset="utf-8"><title>Qwen4 服务性能</title>
<style>body{font:15px system-ui;margin:3%;color:#153249;background:#f5f8fb}div{overflow:auto;max-height:56vh}
table{border-collapse:collapse;background:white}td,th{padding:7px 12px;text-align:right;white-space:nowrap}
th{position:sticky;top:0;background:#143954;color:white}tr:nth-child(even){background:#e8f1f4}
tr:hover{background:#c1e9e7}h2{margin-top:32px}b{color:#993414}</style>""",
        f"<h1>Qwen4 · 910B4 TP{key['tp']} · {fmt(key['worker'])}</h1>",
        "<p>BF16 · MTP3 · Query Rewrite · 毫秒。PC、MTP、valid_stop 为 0–1 比例。空值表示未采到。</p>",
    ]
    if key.get("engine_probe"):
        parts.append(f"<p>EngineCore · pending={key['pending']} · 详见 engine.json 和 engine_gaps.csv。</p>")
    parts.extend("<p><b>" + fmt(w) + "</b></p>" for w in key["warnings"])
    for title, desc, rows, fields in [
        (
            "HTTP 端到端",
            "独立无插桩波。时延取请求均值，P95 单列。",
            key["clean"],
            "concurrency n e2e_ms p95_ms ttft_ms tpot_ms queue_ms "
            "prefill_ms decode_ms tps output_tokens pc mtp valid_stop capped",
        ),
        (
            "主模型图命中",
            "整波 events 的跨 rank 配对步数。命中含 FULL 和 PIECEWISE。Eager 时间占比按 rank 0 主模型 execute 计算。",
            key["graph_hits"],
            "c phase steps full piecewise eager hit_pct eager_execute_pct_rank0",
        ),
        (
            "相邻步骤间隔",
            "sample_tokens 结束到下一步 execute 开始。先取各 rank 中位数。Event 和 Host 不相加，间隔不等同于空闲。",
            key["step_gaps"],
            "c wave transition count event_p50_ms event_p95_ms event_max_ms "
            "host_p50_ms host_p95_ms host_max_ms event_ge_5ms",
        ),
        (
            "逐 rank 设备对齐",
            "stage 仅使用分段所需的标记。未对齐的 rank 不计入设备统计。部分结果另存 partial_*.csv。",
            key["audit"],
            "c rank status alignment matched_edges expected_edges alignment_error_us tasks",
        ),
        (
            "分阶段与各 rank",
            "整波 Event 诊断。mean_ms 和 p95_ms 为 worker 步时延，子阶段存在包含关系。",
            key["phases"],
            "c phase route rank steps mean_n mean_rows mean_pad mean_ms p95_ms "
            "execute_ms metadata_ms sample_tokens_ms sample_ms mtp_ms execute_host_ms",
        ),
        (
            "连续 trace",
            "按 rank 和步骤等权平均。计算独占、通信独占、重叠和未覆盖时段互斥。HCCL 等待与传输仅汇总已匹配字段。",
            key["segments"],
            "c phase scope steps span_ms compute_only_ms comm_only_ms overlap_ms uncovered_ms "
            "wait_ms transit_ms first_two_ar_wait_ms first_two_ar_transit_ms "
            "matched_wait matched_transit collectives",
        ),
        (
            "主干通信分 rank",
            "前两次 AllReduce 按每步主干内的调用顺序取样。只有两次都匹配才计入均值。",
            key["target_ranks"],
            "c phase rank steps span_ms wait_ms transit_ms first_two_ar_wait_ms first_two_ar_transit_ms "
            "matched_wait matched_transit collectives",
        ),
        (
            "算子热点",
            "按采样窗口内各 rank 累计耗时排序。算子可并行，累计值不能作为端到端时延。",
            key["operators"],
            "c phase scope name calls sum_ms mean_us",
        ),
        (
            "Host API 热点",
            "按调用开始时间归入最内层已标注的 Host 阶段。其间可能存在异步操作。",
            key["runtime"],
            "c phase scope name calls sum_ms mean_us",
        ),
    ]:
        parts.extend([f"<h2>{title}</h2><p>{desc}</p>", table(rows, fields.split())])
    return "".join(parts) + "</html>"


def report(base, do_export=False):
    plan = read(base / "plan.json")
    tp = plan["tp"]
    tables = defaultdict(list)
    warnings = []
    if not plan.get("complete"):
        warnings.append("采集未完整结束，仅报告已保存波次")
    engines = {}
    checks = check.header(plan)
    intervals = gaps.header(plan)
    tables["clean"] = [run["clean"] for run in plan["runs"]]
    for c, wave, folder, item, records in check.waves(base, plan):
        name = f"c{c}_{wave}"
        checks["waves"][name] = item
        intervals[name] = gaps.entry(records, item, wave == "trace")
        if not item["all_recorded_batches_paired"]:
            warnings.append(f"C{c} {wave} 只配对 {item['paired']}/{item['captured']} 个有效步，请核对 check.json")
        if wave == "trace" and item["captured"] < item["requested"]:
            warnings.append(f"C{c} trace 计划 {item['requested']} 次调用，记录 {item['captured']} 个有效批次")
        if item.get("unexplained_steps"):
            warnings.append(f"C{c} {wave} 有无法解释的缺步或孤立记录，命中率仅针对已配对批次")
        if any(a.get("outside_batches", 0) for a in item["rank_audit"]):
            warnings.append(f"C{c} {wave} 已排除不带 batch 的调用，详见 check.json")
        for rank, record in enumerate(records):
            tables["steps"].extend(events(c, wave, rank, record))
            if record.get("wave_counters"):
                tables["counters"].append(dict(c=c, wave=wave, rank=rank, **record["wave_counters"]))
        missing = {"prefill", "mix", "decode"} - set(item.get("paired_only", {}))
        if c == 1:
            missing.discard("mix")
        if missing:
            warnings.append(f"C{c} {wave} 未覆盖 {', '.join(sorted(missing))}")
        for transition, g in intervals[name].items():
            if not isinstance(g, dict):
                continue
            row = dict(c=c, wave=wave, transition=transition, count=g["count"], event_ge_5ms=g["event_ge_5ms"])
            for kind in ("event", "host"):
                for p, t in zip(("p50", "p95", "max"), g[kind + "_ms"]):
                    row[f"{kind}_{p}_ms"] = t
            tables["step_gaps"].append(row)
        if wave == "events":
            if plan.get("engine_probe"):
                try:
                    if not item["all_recorded_batches_paired"] or item["unexplained_steps"]:
                        raise ValueError("unpaired batches")
                    summary, joined = engine_report.join(c, read(folder / "engine.json"), records, plan["pending"])
                    engines[str(c)] = summary
                    tables["engine_gaps"].extend(joined)
                    if plan["pending"] == 2 and not summary["queued_targets"]:
                        warnings.append(f"C{c} pending=2 未观察到第二批在途")
                    if summary["final_queue"]:
                        warnings.append(f"C{c} 插桩结束时仍有在途批次，尾部回收未完整记录")
                except (KeyError, ValueError, TypeError, OSError) as exc:
                    engines[str(c)] = {"error": str(exc) if type(exc) is ValueError else type(exc).__name__}
                    warnings.append(f"C{c} EngineCore 无法配对，请查看 report/engine.json")
            for phase, g in item.get("paired_only", {}).items():
                tables["graph_hits"].append(
                    dict(
                        c=c,
                        phase=phase,
                        steps=g["steps"],
                        hit_pct=g["hit_pct"],
                        eager_execute_pct_rank0=g["eager_execute_pct_rank0"],
                        **{k: g["routes"].get(k, 0) for k in ("full", "piecewise", "eager")},
                    )
                )
            continue
        trace = defaultdict(list)
        check.check_trace(folder, item, records, do_export, partial(details, c, trace))
        aligned = []
        for a in item["rank_audit"]:
            rank = a["rank"]
            d = a["device"]
            tables["audit"].append(
                dict(
                    c=c,
                    rank=rank,
                    alignment_error_us=d.get("worst_error_us"),
                    **{
                        k: d.get(k)
                        for k in ("status", "tasks", "alignment", "matched_edges", "expected_edges", "all_edges_error")
                    },
                    **d.get("skipped", {}),
                )
            )
            if d["status"] == "aligned":
                aligned.append(rank)
            else:
                warnings.append(f"C{c} rank {rank} 设备解析失败，{d['status']}")
        prefix = (
            ""
            if len(aligned) == tp and item["all_recorded_batches_paired"] and not item.get("unexplained_steps")
            else "partial_"
        )
        if prefix and aligned:
            warnings.append(f"C{c} 仅保留部分设备明细，rank {aligned}，见 partial_*.csv，不纳入完整 TP 汇总")
        for table, rows in trace.items():
            tables[prefix + table].extend(rows)
    tables["phases"] = list(phases([x for x in tables["steps"] if x["wave"] == "events"]))
    seg = aggregate(tables["segments"])
    if any(x["matched_wait"] != x["collectives"] or x["matched_transit"] != x["collectives"] for x in seg):
        warnings.append("部分 HCCL 明细缺失。请核对匹配数，缺失值不能视为零。")
    if any(not x["calls"] for x in tables["segments"] if x["scope"] == "target"):
        warnings.append("部分主干未识别到集合通信，检查原始 trace 与 CANN 导出格式")
    if seg and not tables["runtime"]:
        warnings.append("未匹配 Host API，请核对 trace_view.json 的时间轴")
    key = dict(
        schema="q4_serving_report_1",
        tp=tp,
        worker=plan["worker"],
        versions=plan["versions"],
        input_sha256=plan["input_sha256"],
        clean=tables["clean"],
        wave_counters=tables["counters"],
        audit=tables["audit"],
        pending=plan.get("pending"),
        engine_probe=plan.get("engine_probe", False),
        graph_hits=tables["graph_hits"],
        step_gaps=tables["step_gaps"],
        phases=tables["phases"],
        segments=seg,
        target_ranks=rank_summary(tables["segments"]),
        operators=hotspots(tables["operators"], "op"),
        runtime=hotspots(tables["runtime"], "api"),
        warnings=warnings,
    )
    folder = base / "report"
    folder.mkdir(exist_ok=True)
    detail_names = ("communication", "runtime", "operators", "segments")
    for name in (
        "clean",
        "counters",
        "phases",
        "steps",
        "audit",
        "graph_hits",
        "engine_gaps",
        "step_gaps",
        *detail_names,
        *("partial_" + k for k in detail_names),
    ):
        save(folder, name, tables[name])
    if engines:
        data = dict(pending=plan["pending"], stats="p50,p95,max in ms", runs=engines)
        (folder / "engine.json").write_text(json.dumps(data, allow_nan=False) + "\n", encoding="utf-8")
    else:
        (folder / "engine.json").unlink(missing_ok=True)
    for name, data in (("check", checks), ("gaps", intervals)):
        (folder / f"{name}.json").write_text(
            json.dumps(data, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    (folder / "key.json").write_text(
        json.dumps(key, allow_nan=False, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (folder / "report.html").write_text(page(key), encoding="utf-8")
    for warning in warnings:
        print("WARNING", warning)
    print("Report", folder, flush=True)
    return key


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--export", action="store_true", help="Export missing CANN text files locally, one rank at a time"
    )
    args = parser.parse_args()
    report(args.directory, args.export)
