"""Generate Scientific Reports revision table fragments for overleaf/."""
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "analysis"
EVIDENCE = ROOT / "evidence"
OVERLEAF = ROOT / "overleaf"


def qasm_depth(qasm_str):
    layers = {}
    for line in qasm_str.splitlines():
        s = line.strip()
        if (
            not s
            or s.startswith(("//", "OPENQASM", "qubit", "bit", "qreg", "creg", "include", "b[", "measure"))
            or "= measure" in s
        ):
            continue
        qs = re.findall(r"q\[(\d+)\]", s)
        if not qs:
            continue
        lvl = max(layers.get(int(q), 0) for q in qs) + 1
        for q in qs:
            layers[int(q)] = lvl
    return max(layers.values()) if layers else 0


def load_runner_ladders():
    runners_dir = EVIDENCE / "recovered_hardware" / "runners"
    ladders = {}
    for fn in ("braket_noise_ladder.py", "braket_noise_ladder_big.py", "braket_noise_ladder_full.py"):
        tree = ast.parse((runners_dir / fn).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "LADDER" for t in node.targets
            ):
                ladders[fn] = {r["name"]: r for r in ast.literal_eval(node.value)}
    return ladders


def main():
    rh = json.loads((ANALYSIS / "recovered_hardware.json").read_text(encoding="utf-8"))
    comp = json.loads((ANALYSIS / "larger_noiseless" / "comparison.json").read_text(encoding="utf-8"))
    sens = json.loads((ANALYSIS / "sensitivity_results.json").read_text(encoding="utf-8"))
    classical = json.loads((ANALYSIS / "revision" / "classical.json").read_text(encoding="utf-8"))

    ln_by_sha = {r["circuit_sha256"]: r for r in comp["rows"]}
    for q in (25, 30, 35):
        d = json.loads((ANALYSIS / "revision" / f"noiseless_{q}.json").read_text(encoding="utf-8"))
        ln_by_sha[d["circuit_sha256"]] = d

    sa_by_name = {
        item["name"]: round(item["sa_success_fraction"] * 100)
        for item in classical
        if abs(item["lambda"] - 0.6) < 1e-9
    }
    runner_ladders = load_runner_ladders()

    records = []
    sha_groups = {}
    for r in rh["rows"]:
        uid = r["task_uuid"]
        sha = r["circuit_sha256"]
        task_path = EVIDENCE / "recovered_hardware" / "tasks" / f"{uid}.json"
        tjson = json.loads(task_path.read_text(encoding="utf-8"))
        depth = qasm_depth(tjson.get("additionalMetadata", {}).get("action", {}).get("source", ""))

        shots = r["shots"]
        valid = r["valid_count"]
        opt = r["optimum_count"]
        ci_lo, ci_hi = r["valid_ci95"]

        if isinstance(r.get("ideal_qaoa"), dict):
            iq = r["ideal_qaoa"]
        else:
            methods = ln_by_sha[sha]["methods"]
            iq = methods.get("ideal_qaoa") or methods.get("noiseless_qaoa") or methods["ideal"]

        id_f = iq["feasibility"]
        id_po = iq["optimum_probability"]
        pr_f = r["initial_product_feasibility"]
        pr_po = r["initial_product_optimum_probability"]

        runner_used = r["matching_runners"][0]
        if runner_used == "braket_noise_ladder_ext.py":
            runner_used = "braket_noise_ladder_full.py"
        rung = runner_ladders[runner_used][r["name"]]
        if rung.get("params_source") == "transferred":
            pmethod = "Transferred (20q; 0 iters)"
        elif "braket_noise_ladder.py" in r["matching_runners"]:
            pmethod = "Sim. Adam (60 steps, Jul 3)"
        else:
            pmethod = "Sim. statevec. (Jul 11)"

        rec = {
            "dt": r["created_utc"][5:10] + " " + r["created_utc"][11:16],
            "q": r["qubits"],
            "n": r["drugs"],
            "D": r["doses"],
            "F": r["feasible_states"],
            "N": shots,
            "v": valid,
            "o": opt,
            "hw_f": valid / shots,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "hw_po": opt / shots,
            "hw_pof": (opt / valid) if valid > 0 else 0.0,
            "mean_u": r["mean_normalized_quality"],
            "id_po": id_po,
            "id_pof": (id_po / id_f) if id_f > 0 else 0.0,
            "pr_po": pr_po,
            "pr_pof": (pr_po / pr_f) if pr_f > 0 else 0.0,
            "uf_po": r["uniform_feasible_optimum_probability"],
            "cx": r["cnot_count"],
            "depth": depth,
            "sha8": sha[:8],
            "full_sha": sha,
            "pmethod": pmethod,
            "orig6": r["original_six"],
            "headline12": r["original_six"] or (r["qubits"] >= 18),
            "sa_pct": sa_by_name.get(r["name"], 100),
        }
        records.append(rec)
        sha_groups.setdefault(rec["sha8"], []).append(rec)

    def write_tex(filename, macro, row_lines):
        content = "\n".join([f"\\newcommand{{\\{macro}}}{{%"] + row_lines + ["}\n"])
        (OVERLEAF / filename).write_text(content, encoding="utf-8")

    write_tex(
        "table1_rows.tex",
        "TableOneRows",
        [
            f"{r['q']} & {r['n']} & {r['D']} & {r['cx']} & {r['depth']} & {r['F']} & "
            f"{r['v']}/{r['N']} & {r['hw_f']*100:.1f} ({r['ci_lo']*100:.1f}--{r['ci_hi']*100:.1f}) & "
            f"{r['o']}/{r['N']} & {r['hw_po']*100:.2f} & {r['hw_pof']*100:.2f} & {r['sa_pct']} \\\\"
            for r in records
            if r["orig6"]
        ],
    )

    write_tex(
        "recovered_rows.tex",
        "RecoveredRows",
        [
            f"{r['q']} & {r['n']} & {r['D']} & {r['dt']} & {r['v']}/{r['N']} & "
            f"{r['hw_f']*100:.1f} ({r['ci_lo']*100:.1f}--{r['ci_hi']*100:.1f}) & "
            f"{r['o']} & {r['hw_po']*100:.2f} & {r['hw_pof']*100:.2f} \\\\"
            for r in records
            if not r["orig6"]
        ],
    )

    map_rows = []
    seen = set()
    for r in records:
        s8 = r["sha8"]
        if s8 in seen:
            continue
        seen.add(s8)
        grp = sha_groups[s8]
        shots_str = "/".join(str(x["N"]) for x in grp)
        is_orig6 = any(x["orig6"] for x in grp)
        is_hl12 = any(x["headline12"] for x in grp)
        hl = "Yes (Orig 6)" if is_orig6 else ("Yes (Larger 6)" if is_hl12 else "No (Jul 11)")
        map_rows.append(
            f"\\texttt{{{s8}}} & {r['q']} ({r['n']},{r['D']}) & {r['cx']} & {r['depth']} & "
            f"{len(grp)} ({shots_str}) & {hl} & {r['pmethod']} \\\\"
        )
    write_tex("table_circuit_map.tex", "CircuitMapRows", map_rows)

    write_tex(
        "supp_cond_rows.tex",
        "SupplementCondRows",
        [
            f"{r['q']} & {r['pr_po']*100:.3f} & {r['pr_pof']*100:.3f} & "
            f"{r['id_po']*100:.3f} & {r['id_pof']*100:.3f} & {r['uf_po']*100:.3f} & "
            f"{r['v']}/{r['N']} & {r['hw_po']*100:.2f} & {r['hw_pof']*100:.2f} \\\\"
            for r in records
            if r["orig6"]
        ],
    )

    larger_rows = []
    seen_larger = set()
    for r in records:
        if r["q"] >= 18 and r["sha8"] not in seen_larger:
            seen_larger.add(r["sha8"])
            methods = ln_by_sha[r["full_sha"]]["methods"]
            iq = methods.get("ideal_qaoa") or methods.get("noiseless_qaoa") or methods["ideal"]
            pr = methods.get("initial_product") or methods["prior"]
            uf = methods["uniform_feasible"]
            for label, d in (("Ideal QAOA", iq), ("Initial product", pr), ("Uniform feasible", uf)):
                pf = d["feasibility"]
                po = d["optimum_probability"]
                pof = (po / pf) if pf > 0 else 0.0
                phit = 1.0 - (1.0 - po) ** 200
                mu = d["conditional_mean_normalized_score"] * 100.0
                larger_rows.append(
                    f"{r['q']} & {r['F']} & {label} & {pf*100:.2f} & {po*100:.4f} & "
                    f"{pof*100:.4f} & {phit*100:.2f} & {mu:.1f} \\\\"
                )
    write_tex("supp_larger_controls.tex", "LargerControlRows", larger_rows)

    write_tex(
        "supp_larger_hardware.tex",
        "LargerHardwareRows",
        [
            f"{r['q']} & {r['dt']} & {r['v']}/{r['N']} & {r['hw_f']*100:.1f} & "
            f"{r['hw_po']*100:.2f} & {r['hw_pof']*100:.2f} & {r['mean_u']*100:.1f} \\\\"
            for r in records
            if r["q"] >= 18
        ],
    )

    panel_rows = []
    for row in sens["rows"]:
        m = row["methods"]
        iq = m["ideal_qaoa"]
        pr = m["warm_start_only"]
        uf = m["uniform_feasible"]
        id_pof = iq["optimum_probability"] / iq["feasibility"]
        pr_pof = pr["optimum_probability"] / pr["feasibility"]
        panel_rows.append(
            f"{row['panel']} & {row['seed']} & {iq['feasibility']*100:.2f} & "
            f"{iq['optimum_probability']*100:.3f} & {id_pof*100:.3f} & "
            f"{pr['optimum_probability']*100:.3f} & {pr_pof*100:.3f} & "
            f"{uf['optimum_probability']*100:.3f}\\\\"
        )
    write_tex("supp_panel_rows.tex", "PanelRows", panel_rows)


if __name__ == "__main__":
    main()
