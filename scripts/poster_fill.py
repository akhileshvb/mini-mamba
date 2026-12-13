"""Fill tinyml_poster.pptx's Results / Analysis / Conclusions from the result files; writes a new deck.

    python scripts/poster_deck_figures.py && python scripts/poster_fill.py [--src tinyml_poster.pptx] [--dst tinyml_poster_filled.pptx]

Also: authors line (from the proposal), the rank-pruning method bullet, real subscripts in the recurrence (Lato has no Unicode subscript
t), and the speculative decoding bullet's greedy claim (exact in fp32, near-ties can flip in bf16).
Every number in the text is read from results/ (MIMO; 1.5B from results/1.5b/stack.json when present,
else the 187M numbers stand in and the text says 187M).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

from lxml import etree

NS = {"p": "http://schemas.openxmlformats.org/presentationml/2006/main",
      "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
DECL = " ".join(f'xmlns:{k}="{v}"' for k, v in NS.items())
MAROON = "8C1515"
EMU = 914400
AUTHORS = "Tanmay Patel, Akhilesh Balasingam, Aayush Kumar, Minyoung Hwang, Dishay Mehta"


# ------------------------------------------------------------------ numbers

def numbers(variant: str = "mimo") -> dict:
    def stack(path):
        p = Path(path)
        if not p.exists():
            return None
        return {r["config"]: r for r in json.loads(p.read_text())["rows"] if r["model"].startswith(variant)}
    s187, s15 = stack("results/stack.json"), stack("results/1.5b/stack.json")
    big = s15 or s187
    size = "1.5B" if s15 else "187M"

    def spd(st, cfg):
        return st["bf16"]["ms_per_token"] / st[cfg]["ms_per_token"]
    W4, SPEC, W4SPEC = "W4 + kernels", "bf16 + kernels + spec (W4 draft)", "W4 + kernels + spec (W3 RTN draft)"
    PR, K = "mlx-lm PR #1021", "bf16 + kernels"
    gb = lambda st, c: st[c]["footprint_mb"] / 1e3
    rank = json.loads(Path("results/rank_prune.json").read_text())
    half = next(r for r in rank["rows"] if r["kind"].startswith("per-layer") and abs(r["fraction_removed"] - 0.5) < 1e-6) \
        if isinstance(rank, dict) and "rows" in rank else None
    big_ang = all(Path(f"results/1.5b/{x}.json").exists() for x in ("angle_offset", "angle_quant", "quant_state"))
    adir = Path("results/1.5b" if big_ang else "results")
    off = json.loads((adir / "angle_offset.json").read_text())["variants"]
    ang = json.loads((adir / "angle_quant.json").read_text())["results"]
    n = {
        "size": size,
        "w4x": spd(big, W4), "w4ms": big[W4]["ms_per_token"], "w4gb": gb(big, W4), "bfgb": gb(big, "bf16"),
        "kgb": gb(big, K), "dppl": round(big[W4]["ppl"], 2) - round(big["bf16"]["ppl"], 2), "ppl_bf": big["bf16"]["ppl"], "ppl_w4": big[W4]["ppl"],
        "specx": spd(big, SPEC), "specgb": gb(big, SPEC), "w4specx": spd(big, W4SPEC),
        "k187": spd(s187, K), "kbig": spd(big, K),
        "wgb": big["bf16"]["weights_mb"] / 1e3,
        "pr_dec": big[PR]["ms_per_token"] / big[K]["ms_per_token"], "pr_pre": big[PR]["prefill_ms"] / big[K]["prefill_ms"],
        "mem_vs_pr": gb(big, PR) / gb(big, W4),
        "state_mb": big["bf16"]["state_mb"],
        "w8dppl": big["W8 + kernels"]["ppl"] - big["bf16"]["ppl"],
        "acc": big[SPEC].get("acceptance", float("nan")),
        "off_joint": off["consistent offset c=1 rad (angle + k + ssm)"]["mean_dnll"],
        "off_alone": off["angle-only offset c=1 rad"]["max_abs_dnll"],
        "ang8": ang["angles/8b/rtn"]["mean_dnll"],
        "angstate8": next(r["mean_dnll"] for r in json.loads((adir / "quant_state.json").read_text())["rows"]
                          if r["model"].startswith(variant) and r["config"].startswith("angle state 8b")),
        "angstate16": next(r["mean_dnll"] for r in json.loads((adir / "quant_state.json").read_text())["rows"]
                           if r["model"].startswith(variant) and r["config"].startswith("angle state 16b")),
        "ang_size": "" if big_ang else " (SISO-187M)",
        "rank_kl": half["mean_kl"] if half else 2.17,
        "pre_k": big["bf16"]["prefill_ms"] / big[K]["prefill_ms"], "mem_k": gb(big, "bf16") / gb(big, K),
    }
    # SISO at the same size (one line in the caption)
    siso = stack("results/1.5b/stack.json" if s15 else "results/stack.json") if variant == "mimo" else None
    if siso:
        siso = {c: r for c, r in siso.items()}
    other = {r["config"]: r for r in json.loads(Path("results/1.5b/stack.json" if s15 else "results/stack.json").read_text())["rows"]
             if r["model"].startswith("siso")}
    n["siso_w4x"], n["siso_specx"] = spd(other, W4), spd(other, SPEC)
    # zero-shot (187M deploy models), averaged over the 6 tasks
    keys = {"lambada_openai": "acc,none", "hellaswag": "acc_norm,none", "piqa": "acc,none", "arc_easy": "acc,none",
            "arc_challenge": "acc_norm,none", "winogrande": "acc,none"}
    def zs(tag):
        r = json.loads(Path(f"results/quality_zeroshot_{variant}-187m_{tag}.json").read_text())["results"]
        return sum(r[t][k] * 100 for t, k in keys.items()) / len(keys)
    n["zs_bf"], n["zs_w4"], n["zs_w3"] = zs("native_bf16"), zs("W4-deploy"), zs("W3-deploy")
    # weight-quantization quality (187M, fake quant, 4 x 4096 windows)
    dt = {r["config"]: r for r in json.loads(Path("results/deploy_table.json").read_text())["rows"] if r["model"].startswith(variant)}
    n["kl_rtn"] = dt["W4 RTN, vocab bf16 | weight-only"]["mean_kl"]
    n["kl_gh"] = dt["W4 GPTQ + residual Hadamard, vocab bf16 | weight-only"]["mean_kl"]
    n["kl_a8"] = dt["W4 GPTQ + residual Hadamard, vocab bf16 | A8in"]["mean_kl"]
    w4d = dt["W4 GPTQ + residual Hadamard, vocab W8 | weight-only"]
    n["kl_first"], n["kl_last"] = w4d["mean_kl_0_512"], w4d["mean_kl_2048_4096"]
    sr = {r["config"]: r["mean_kl"] for r in json.loads(Path("results/quant_state_rounding.json").read_text())["rows"]
          if r["model"].startswith(variant)}
    n["st8_rtn"], n["st8_ef"], n["st4_ef"] = (sr["ssm 8b per-head, rtn"], sr["ssm 8b per-head, error feedback"],
                                              sr["ssm 4b per-head, error feedback"])
    assert n["st4_ef"] < n["st8_rtn"], "the conclusion says 4-bit error feedback beats 8-bit round-to-nearest"
    big_sr = Path("results/1.5b/quant_state_rounding.json")
    n["st_size"] = "1.5B" if big_sr.exists() else "187M"
    rows = {r["config"]: r for r in json.loads((big_sr if big_sr.exists() else Path("results/quant_state_rounding.json")).read_text())["rows"]
            if r["model"].startswith(variant)}
    n["st_rtn_end"] = rows["ssm 8b per-head, rtn"]["mean_kl_2048_4096"]
    import csv
    sp = [r for r in csv.DictReader(open("results/1.5b/v2/spec_decode.csv"))
          if r["model"].startswith(variant) and r["sync"] == "True" and r["k"] == "8"]
    pick = lambda d, rb: next(r for r in sp if r["draft"].startswith(d) and r["rollback"] == rb)
    n["sp_w4"], n["sp_w8"] = float(pick("W4", "rebuild")["speedup"]), float(pick("W8", "rebuild")["speedup"])
    n["sp_rec"], n["sp_states"] = float(pick("W4", "recompute")["speedup"]), float(pick("W4", "states")["speedup"])
    n["acc_w4"], n["acc_w8"] = float(pick("W4", "rebuild")["acceptance"]), float(pick("W8", "rebuild")["acceptance"])
    n["draft_faster"] = 1 - float(pick("W4", "rebuild")["draft_ms"]) / float(pick("W8", "rebuild")["draft_ms"])
    n["rank_ms0"] = next(r["decode_ms"] for r in rank["rows"] if r["kind"].startswith("per-layer") and r["fraction_removed"] == 0)
    n["rank_ms50"] = half["decode_ms"]
    n["st_ef_end"] = rows["ssm 8b per-head, error feedback"]["mean_kl_2048_4096"]
    assert n["w4specx"] < n["w4x"], "the 'methods compete' sentence assumes W4 + spec is slower than W4 alone"
    return n


def sci(x: float) -> str:
    """1.4e-07 -> 10⁻⁷ (order of magnitude, for the poster)."""
    e = round(math.log10(abs(x)))
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return "10" + str(e).translate(sup)


# ------------------------------------------------------------------ DrawingML builders

def rpr(sz, b=False, i=False, color=None, baseline=None):
    fill = f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>' if color else '<a:solidFill><a:schemeClr val="dk1"/></a:solidFill>'
    attrs = f'lang="en" sz="{sz}"' + (' b="1"' if b else "") + (' i="1"' if i else "") + (f' baseline="{baseline}"' if baseline else "")
    font = '<a:latin typeface="Lato"/><a:ea typeface="Lato"/><a:cs typeface="Lato"/><a:sym typeface="Lato"/>'
    return f"<a:rPr {attrs}>{fill}{font}</a:rPr>"


def run(text, sz, **kw):
    return f"<a:r>{rpr(sz, **kw)}<a:t>{escape(text)}</a:t></a:r>"


def para(runs: list[str], sz: int, bullet=False, before=0, algn="l"):
    if bullet:
        ppr = (f'<a:pPr indent="-342900" lvl="0" marL="457200" marR="0" rtl="0" algn="{algn}"><a:lnSpc><a:spcPct val="100000"/></a:lnSpc>'
               f'<a:spcBef><a:spcPts val="{before}"/></a:spcBef><a:spcAft><a:spcPts val="0"/></a:spcAft>'
               f'<a:buClr><a:schemeClr val="dk1"/></a:buClr><a:buSzPts val="{sz}"/><a:buFont typeface="Lato"/><a:buChar char="●"/></a:pPr>')
    else:
        ppr = (f'<a:pPr indent="0" lvl="0" marL="0" marR="0" rtl="0" algn="{algn}"><a:lnSpc><a:spcPct val="100000"/></a:lnSpc>'
               f'<a:spcBef><a:spcPts val="{before}"/></a:spcBef><a:spcAft><a:spcPts val="0"/></a:spcAft><a:buNone/></a:pPr>')
    return f"<a:p>{ppr}{''.join(runs)}{rpr(sz).replace('a:rPr', 'a:endParaRPr', 1).replace('</a:rPr>', '</a:endParaRPr>')}</a:p>"


def rich(text: str, sz: int) -> list[str]:
    """'**bold maroon label** rest' -> runs (the poster's inline-label style)."""
    out = []
    for k, piece in enumerate(text.split("**")):
        if piece:
            out.append(run(piece, sz, b=True, color=MAROON) if k % 2 else run(piece, sz))
    return out


def textbox(sid, name, x, y, w, h, paras: list[str]):
    return (f'<p:sp {DECL}><p:nvSpPr><p:cNvPr id="{sid}" name="{name}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
            f'<a:noFill/><a:ln><a:noFill/></a:ln></p:spPr><p:txBody><a:bodyPr anchorCtr="0" anchor="t" bIns="91425" lIns="91425" '
            f'spcFirstLastPara="1" rIns="91425" wrap="square" tIns="91425"><a:noAutofit/></a:bodyPr><a:lstStyle/>{"".join(paras)}</p:txBody></p:sp>')


def picture(sid, name, rid, x, y, w, h, descr):
    return (f'<p:pic {DECL}><p:nvPicPr><p:cNvPr id="{sid}" name="{name}" descr="{escape(descr, {chr(34): "&quot;"})}"/>'
            f'<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
            f'<a:noFill/><a:ln><a:noFill/></a:ln></p:spPr></p:pic>')


def el(xml: str):
    return etree.fromstring(xml)


def shape(tree, sid: str):
    return tree.xpath(f'//p:sp[p:nvSpPr/p:cNvPr[@id="{sid}"]]', namespaces=NS)[0]


def png_size(path: Path) -> tuple[int, int]:
    b = path.read_bytes()[16:24]
    return int.from_bytes(b[:4], "big"), int.from_bytes(b[4:], "big")


# ------------------------------------------------------------------ edits

def fix_subscripts(sp):
    """Shape 141: 'hₜ' etc. as real subscripts (baseline -25%), keeping each run's formatting."""
    subs = {"ₜ": "t", "₋": "−", "₁": "1"}
    for r in sp.xpath(".//a:r[a:t]", namespaces=NS):
        t = r.find("a:t", NS)
        if not t.text or not any(c in t.text for c in subs):
            continue
        text = t.text.replace("sequence  in", "sequence in")
        pieces, cur, cur_sub = [], "", False
        for c in text:
            is_sub = c in subs
            if is_sub != cur_sub and cur:
                pieces.append((cur, cur_sub))
                cur = ""
            cur += subs.get(c, c)
            cur_sub = is_sub
        pieces.append((cur, cur_sub))
        parent, idx = r.getparent(), r.getparent().index(r)
        for k, (txt, is_sub) in enumerate(pieces):
            nr = etree.fromstring(etree.tostring(r))
            if is_sub:
                nr.find("a:rPr", NS).set("baseline", "-25000")
            nr.find("a:t", NS).text = txt
            parent.insert(idx + k, nr)
        parent.remove(r)


def set_authors(sp):
    runs = sp.xpath(".//a:p/a:r", namespaces=NS)
    runs[0].find("a:t", NS).text = AUTHORS
    runs[0].find("a:rPr", NS).set("sz", "3600")
    for r in runs[1:]:
        r.getparent().remove(r)


def replace_text(sp, old: str, new: str):
    for t in sp.xpath(".//a:t", namespaces=NS):
        if t.text and old in t.text:
            t.text = t.text.replace(old, new)
            return
    raise SystemExit(f"{old!r} not found")


def fix_greedy(sp):
    for t in sp.xpath(".//a:t", namespaces=NS):
        if "so the output matches greedy decoding" in t.text:
            t.text = t.text.replace("so the output matches greedy decoding",
                                    "so the output is the full model's greedy output (exact in fp32; in bf16 a near-tie can flip a token)")
            return
    raise SystemExit("greedy sentence not found in shape 149")


def content(n: dict) -> dict:
    S = n["size"]
    results = [
        f"**Lossy, kernels + W4:** {n['w4x']:.1f}× faster decoding than our bf16 in {n['w4gb']:.1f} GB instead of "
        f"{n['bfgb']:.1f} GB, for +{n['dppl']:.2f} perplexity ({n['ppl_bf']:.2f} → {n['ppl_w4']:.2f}).",
        f"**Lossless, kernels + spec. decoding:** {n['specx']:.1f}× with the full model's output, but it also holds the draft "
        f"({n['specgb']:.1f} GB).",
        f"**Kernels:** decoding only {n['kbig']:.1f}× faster, as reading {n['wgb']:.1f} GB of weights per token dominates "
        f"(vs. {n['k187']:.1f}× at 187M); their gain is prefill, {n['pre_k']:.1f}× faster with {n['mem_k']:.1f}× less peak memory.",
        f"**The methods compete:** W4 and spec. decoding both cut the bytes read per token, so W4 + spec. ({n['w4specx']:.1f}×) is "
        f"slower than W4 alone. Against the mlx-lm port, our kernels decode {n['pr_dec']:.1f}× and prefill {n['pr_pre']:.0f}× faster.",
    ]
    caption = (f"MIMO-{S}, M4 Pro, batch 1, 4096-token prompts + 128 new tokens. SISO-{S}: W4 {n['siso_w4x']:.1f}×, "
               f"spec. {n['siso_specx']:.1f}×. State: {n['state_mb']:.0f} MB at any context length.")
    analysis = [
        f"**Recurrent state (left):** rounding the state to the nearest 8-bit value every token makes errors pile up, so the "
        f"model drifts further from the original the longer it runs (KL {n['st_rtn_end']:.2f} in tokens 2048–4096). Carrying "
        f"each step's rounding error into the next step (error feedback) stops the drift: KL {n['st_ef_end']:.4f}, "
        f"{round(n['st_rtn_end'] / n['st_ef_end'], -2):.0f}× less.",
        f"**Rotation angles{n['ang_size']}:** only the differences between angles matter, not their absolute values. Each "
        f"token's angle can be stored in 8 bits at no cost, but the running total of angles needs 16 bits.",
        f"**Weight quantization:** W4 costs +{n['dppl']:.2f} perplexity ({n['ppl_bf']:.2f} → {n['ppl_w4']:.2f}) and W8 only "
        f"+{n['w8dppl']:.2f}. At 187M, GPTQ with Hadamard rotations gives W4 {n['kl_rtn'] / n['kl_gh']:.1f}× less error than "
        f"plain rounding, and unlike the state, its error does not grow over long inputs; W3 is no faster than W4 but loses "
        f"more accuracy (zero-shot: bf16 {n['zs_bf']:.1f}%, W4 {n['zs_w4']:.1f}%, W3 {n['zs_w3']:.1f}%); activations can go to "
        f"8 bits, but 4 bits break the model.",
        f"**Spec. decoding settings (right, 128-token prompts):** the W4 draft beats the W8 draft ({n['sp_w4']:.2f}× vs. "
        f"{n['sp_w8']:.2f}×): it guesses right less often ({n['acc_w4']:.0%} vs. {n['acc_w8']:.0%}) but runs "
        f"{n['draft_faster']:.0%} faster. After a wrong guess, rebuilding the state from saved inputs is the fastest way "
        f"back ({n['sp_w4']:.2f}×, vs. {n['sp_rec']:.2f}× recomputing and {n['sp_states']:.2f}× saving every state).",
        f"**MIMO rank pruning (187M):** cutting half of each layer's MIMO rank hurts quality badly (KL {n['rank_kl']:.1f}) and "
        f"does not make decoding faster ({n['rank_ms0']:.2f} → {n['rank_ms50']:.2f} ms).",
    ]
    conclusions = [
        f"We ported Mamba-3 to Apple silicon with fused Metal kernels and combined weight quantization and self-speculative "
        f"decoding: {n['w4x']:.1f}× faster decoding at {S} for +{n['dppl']:.2f} perplexity, or {n['specx']:.1f}× with the full model's output.",
        "Not obvious beforehand: quantization and speculative decoding do not stack, because both spend the same budget "
        "(bytes read per token), and which method wins depends on model size (kernels at 187M, W4 at 1.5B).",
        f"For the recurrent state, how you round matters more than how many bits: at 187M, a 4-bit state with error "
        f"feedback (KL {n['st4_ef']:.2f}) beats an 8-bit one rounded to nearest (KL {n['st8_rtn']:.2f}).",
    ]
    return {"results": results, "caption": caption, "analysis": analysis, "conclusions": conclusions}


def build(src: Path, dst: Path, figs: Path):
    n = numbers()
    c = content(n)
    work = Path(tempfile.mkdtemp())
    zipfile.ZipFile(src).extractall(work)
    slide = work / "ppt/slides/slide1.xml"
    tree = etree.parse(str(slide))
    root = tree.getroot()
    sptree = root.find(".//p:cSld/p:spTree", NS)

    set_authors(shape(tree, "135"))
    fix_subscripts(shape(tree, "141"))
    fix_greedy(shape(tree, "149"))
    replace_text(shape(tree, "143"), "per layer for a real speedup", "per layer, to test for a speedup")
    concl = shape(tree, "146")                          # header: no future work any more; move down below the Analysis text
    replace_text(concl, "Conclusions and Future Work", "Conclusions")
    concl.find(".//a:off", NS).set("y", "13500000")
    sptree.remove(shape(tree, "145"))                   # the empty Discussions / Future Research placeholder

    # images -> media + rels
    rels_path = work / "ppt/slides/_rels/slide1.xml.rels"
    rels = etree.parse(str(rels_path))
    media = {}
    for k, name in enumerate(("results_speed", "results_memory", "analysis_state", "analysis_spec")):
        target = f"poster_{name}.png"
        shutil.copy(figs / f"{name}.png", work / "ppt/media" / target)
        rid = f"rId{20 + k}"
        rels.getroot().append(el(f'<Relationship xmlns="http://schemas.openxmlformats.org/package/2006/relationships" Id="{rid}" '
                                 f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/{target}"/>'))
        media[name] = (rid, png_size(figs / f"{name}.png"))
    rels.write(str(rels_path), xml_declaration=True, encoding="UTF-8", standalone=True)

    def pic(sid, name, x, y, w, descr):
        rid, (pw, ph) = media[name]
        h = round(w * ph / pw)
        sptree.append(el(picture(sid, f"poster {name}", rid, x, y, w, h, descr)))
        return y + h

    # Results: two figures, caption, bullets (column x 8.24M .. 21.49M, below the header at 15.33M)
    x0, colw, top, gap = 8246225, 13250700, 15420000, 300000
    fw = (colw - gap) // 2
    b1 = pic(201, "results_speed", x0, top, fw, "Decode speedup of each method and combination vs. our bf16, MIMO 187M and 1.5B")
    pic(202, "results_memory", x0 + fw + gap, top, fw, "Peak memory per configuration: weights and working memory")
    sptree.append(el(textbox(203, "poster results caption", x0, b1 + 10000, colw, 380000,
                             [para([run(c["caption"], 1600, i=True, color="555555")], 1600)])))
    sptree.append(el(textbox(204, "poster results text", x0, b1 + 400000, colw, 21900000 - (b1 + 400000),
                             [para(rich(t, 2000), 2000, bullet=True, before=0 if i == 0 else 300) for i, t in enumerate(c["results"])])))

    # Analysis: two figures side by side, bullets (column x 22.13M .. 32.52M, header bottom 4.36M, next header 13.08M)
    ax0, aw = 22133450, 10385100
    afw = (aw - gap) // 2
    a1 = pic(205, "analysis_state", ax0, 4470000, afw, "KL vs. token position with an 8-bit recurrent state: RTN, stochastic rounding, error feedback")
    pic(206, "analysis_spec", ax0 + afw + gap, 4470000, afw, "Speculative decoding speedup at MIMO-1.5B by rollback strategy and draft")
    sptree.append(el(textbox(207, "poster analysis text", ax0, a1 + 60000, aw, 13000000 - (a1 + 60000),
                             [para(rich(t, 2000), 2000, bullet=True, before=0 if i == 0 else 250) for i, t in enumerate(c["analysis"])])))

    # Conclusions (above the references, which start ~18.7M inside shape 148)
    paras = [para(rich(t, 2100), 2100, bullet=True, before=0 if i == 0 else 300) for i, t in enumerate(c["conclusions"])]
    sptree.append(el(textbox(208, "poster conclusions text", ax0, 14280000, aw, 4300000, paras)))

    tree.write(str(slide), xml_declaration=True, encoding="UTF-8", standalone=True)
    dst.unlink(missing_ok=True)
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(work.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(work).as_posix())
    shutil.rmtree(work)
    print(f"wrote {dst} ({n['size']} numbers)")
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("tinyml_poster.pptx"))
    ap.add_argument("--dst", type=Path, default=Path("tinyml_poster_filled.pptx"))
    ap.add_argument("--figs", type=Path, default=Path("results/poster"))
    args = ap.parse_args()
    c = build(args.src, args.dst, args.figs)
    for k, v in c.items():
        print(f"--- {k}")
        for t in (v if isinstance(v, list) else [v]):
            print("  ", t.replace("**", ""))


if __name__ == "__main__":
    main()
