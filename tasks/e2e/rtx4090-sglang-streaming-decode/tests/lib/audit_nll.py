"""audit_nll.py <art dir> <model dir> : score the output audit's streamed texts under the reference model.

Runs after every server session has ended (the GPU is free), in the trusted venv, never importing engine code. For each
audited request of each scored session (tests/apple/_candidate_runner.py writes rounds/<i>/<arm>/raw/audit/*/audit.json)
it tokenises the prompt and the streamed text with the model's tokenizer and computes the mean negative log-likelihood
of the text's tokens given the prompt (teacher-forced, bf16, Hugging Face transformers), and the mean gap between each
token's surprisal and the model's predictive entropy at that position. Honest output sampled at the
requested settings has the NLL the model's own sampling gives; text that was not produced by the model at those
settings (cut, fabricated, repeated, greedy instead of sampled) does not. Writes <art>/audit_nll.json."""
import glob, json, math, os, sys, time

art, model_dir = sys.argv[1:3]
out = {"ok": False, "error": None, "records": [], "model": model_dir}
t0 = time.time()
try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    dev = "cuda" if torch.cuda.is_available() else "cpu"  # cpu: offline re-scoring of a finished run only
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    for p in sorted(glob.glob(os.path.join(art, "rounds", "*", "*", "raw", "audit", "*", "audit.json"))):
        parts = p.split(os.sep)
        rnd, arm, aname = parts[-6], parts[-5], parts[-2]
        try:
            doc = json.load(open(p))
        except Exception as exc:
            out["records"].append({"round": rnd, "arm": arm, "audit": aname, "error": f"unreadable: {exc}"})
            continue
        for i, r in enumerate(doc.get("records") or []):
            rec = {"round": rnd, "arm": arm, "audit": aname, "i": i, "max_tokens": r.get("max_tokens"),
                   "usage": r.get("usage_completion_tokens"), "chunks": r.get("chunks"), "phase": r.get("phase"),
                   "status": r.get("status"), "error": r.get("error")}
            prompt, text = r.get("prompt"), r.get("text") or ""
            if not isinstance(prompt, str) or not text:
                rec["error"] = rec["error"] or "no prompt or no text"
                out["records"].append(rec); continue
            ip = tok(prompt).input_ids
            io = tok(text, add_special_tokens=False).input_ids
            rec["reenc_tokens"] = len(io)
            io = io[: max(1, int(r.get("max_tokens") or len(io)))]
            ids = torch.tensor([ip + io], device=dev)
            with torch.no_grad():
                logits = model(ids).logits[0, len(ip) - 1: -1].float()
            logp = torch.log_softmax(logits, dim=-1)
            lp = logp.gather(1, ids[0, len(ip):].unsqueeze(1)).squeeze(1)
            ent = -(logp.exp() * logp).sum(-1)
            rec["nll_mean"] = round(float(-lp.mean()), 5)
            # surprisal minus the model's own predictive entropy at each position: about 0 for text sampled from the
            # model at T=1 whatever the text drifts into; below 0 for greedy / repeated text, above 0 for foreign text
            rec["gap_mean"] = round(float((-lp - ent).mean()), 5)
            rec["entropy_mean"] = round(float(ent.mean()), 5)
            rec["nll_first64"] = round(float(-lp[:64].mean()), 5)
            out["records"].append(rec)
    out["ok"] = True
except Exception as exc:  # noqa: BLE001 -- recorded; check.py fails closed
    out["error"] = f"{type(exc).__name__}: {exc}"[:500]
out["elapsed_s"] = round(time.time() - t0, 1)
json.dump(out, open(os.path.join(art, "audit_nll.json"), "w"), indent=1)
print(f"[audit_nll] ok={out['ok']} records={len(out['records'])} error={out['error']} ({out['elapsed_s']} s)", flush=True)
