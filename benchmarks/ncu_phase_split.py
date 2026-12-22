#!/usr/bin/env python3
"""Attribute one kernel's Nsight CUDA/SASS CSV to helpers, once per SASS address."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re


ARITHMETIC = {
    "mul_mod", "add_mod", "sub_mod", "signed_to_field", "field_to_signed",
    "ff_to_i32", "reduce128", "lsh_mod", "field_mul", "ff_swap",
    "crt28_shoup_lazy", "crt28_barrett_2p", "crt28_reduce_p", "crt28_mont_mul_lazy",
    "crt28_i32_to_mod", "crt28_bfly2", "crt28_bfly4", "crt28_bfly8", "crt28_r4_fwd",
    "crt28_r8_fwd", "crt28_r4_inv", "crt28_r8_inv", "crt28_shfl_swap_pair",
    "crt28_shfl_transpose_4x2", "crt28_shfl_transpose_8",
}


def function_owners(source):
    clean = re.sub(r"/\*.*?\*/|//[^\n]*", lambda m: "\n" * m[0].count("\n"),
                   source, flags=re.S)
    clean = re.sub(r"__launch_bounds__\([^)]*\)", "", clean)
    owners = {}
    for match in re.finditer(r"(?:__device__|__global__)[^{;]*?\b(\w+)\s*\(", clean):
        start = clean.find("{", match.end())
        if start < 0:
            raise ValueError("Function body not found")
        depth, end = 1, start + 1
        while depth and end < len(clean):
            depth += (clean[end] == "{") - (clean[end] == "}")
            end += 1
        if depth:
            raise ValueError("Unclosed CUDA function body")
        first, last = clean.count("\n", 0, match.start()) + 1, clean.count("\n", 0, end) + 1
        owners.update({line: match[1] for line in range(first, last + 1)})
    return owners


def read_instructions(path, owners, kernel):
    with path.open(newline="") as stream:
        rows = list(csv.reader(stream))
    functions = [row[1] for row in rows if row and row[0] == "Function Name"]
    if functions != [kernel]:
        raise ValueError(f"Expected exactly one function {kernel!r}, found {functions!r}")
    headers = [index for index, row in enumerate(rows) if row and row[0] == "Line No"]
    if len(headers) != 1:
        raise ValueError("Expected exactly one CUDA/SASS table")
    header = rows[headers[0]]
    address_column = header.index("Address")
    sample_column = header.index("Warp Stall Sampling (All Samples)")
    instruction_column = header.index("Instructions Executed")
    instructions, source_line, duplicates = {}, None, 0
    for row in rows[headers[0] + 1:]:
        if len(row) != len(header):
            # ncu does not escape quotes in inline-asm source text. Keep the
            # line number; reject a malformed row only if it carries a SASS PC.
            if not row or not row[0].isdigit() or any(cell.startswith("0x") for cell in row[1:4]):
                raise ValueError("Malformed CUDA/SASS row")
            source_line = int(row[0])
            continue
        if row[0]:
            source_line = int(row[0])
        if not row[address_column].startswith("0x"):
            continue
        pc = int(row[address_column], 16)
        values = tuple(0 if row[index] in ("", "-") else int(row[index].replace(",", ""))
                       for index in (sample_column, instruction_column))
        if pc in instructions:
            duplicates += 1
            if instructions[pc]["counts"] != values:
                raise ValueError(f"Conflicting metrics for SASS address {pc:#x}")
        else:
            instructions[pc] = {"counts": values, "owners": set()}
        if source_line in owners:
            instructions[pc]["owners"].add(owners[source_line])
    if not instructions:
        raise ValueError("No SASS instructions found")
    return instructions, duplicates


def analyze(csv_path, source_path, kernel):
    instructions, duplicates = read_instructions(
        csv_path, function_owners(source_path.read_text()), kernel)
    totals, attribution, runs = {}, {}, []
    previous = None
    origin = min(instructions)
    for pc, instruction in sorted(instructions.items()):
        candidates = instruction["owners"] - ARITHMETIC
        # Prefer the callee's explicit source context over its kernel call site.
        if len(candidates) > 1:
            candidates.discard(kernel)
        if len(candidates) == 1:
            helper, method = next(iter(candidates)), "source_context"
            previous = helper
        elif candidates:
            helper, method, previous = "unmapped", "ambiguous_context", None
        elif instruction["owners"] and instruction["owners"] <= ARITHMETIC and previous:
            helper, method = previous, "preceding_helper_heuristic"
        else:
            helper, method, previous = "unmapped", "no_context", None
        samples, executed = instruction["counts"]
        for destination, name in ((totals, helper), (attribution, method)):
            record = destination.setdefault(name, {"samples": 0, "warp_instructions": 0})
            record["samples"] += samples
            record["warp_instructions"] += executed
        if not runs or runs[-1]["helper"] != helper:
            runs.append({"helper": helper, "start_pc_offset": pc - origin,
                         "end_pc_offset": pc - origin, "samples": 0, "warp_instructions": 0})
        runs[-1]["end_pc_offset"] = pc - origin
        runs[-1]["samples"] += samples
        runs[-1]["warp_instructions"] += executed
    sample_total = sum(record["samples"] for record in totals.values())
    instruction_total = sum(record["warp_instructions"] for record in totals.values())
    if not instruction_total:
        raise ValueError("No executed warp instructions in the source counters")
    for record in totals.values():
        record["sample_fraction"] = record["samples"] / sample_total if sample_total else None
        record["warp_instruction_fraction"] = record["warp_instructions"] / instruction_total
    return {
        "kernel": kernel, "unique_sass_instructions": len(instructions),
        "duplicate_csv_rows_removed": duplicates, "samples": sample_total,
        "warp_instructions": instruction_total, "helpers": totals,
        "attribution": attribution, "address_runs": runs,
        "method": "Deduplicate PC; prefer explicit callee context; otherwise inherit preceding helper for arithmetic only",
        "limits": ["Address order is not execution order; arithmetic attribution is a heuristic.",
                   "Sample fractions are not measured phase durations.",
                   "Compare totals with kernel-level counters before interpreting fractions."],
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Nsight Compute CUDA/SASS CSV path")
    parser.add_argument("source", type=Path, help="generated CUDA source file path")
    parser.add_argument("kernel", help="CUDA kernel function name")
    parser.add_argument("--output", type=Path, help="output JSON report path (default: stdout)")
    args = parser.parse_args()
    result = analyze(args.csv, args.source, args.kernel)
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
