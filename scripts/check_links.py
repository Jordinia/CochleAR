import os, re, sys
base = "/vault/20-courses/2026-fall/Artificial Intelligence and Intelligent Medicine/project/research/gamma-knife"
# Obsidian resolves [[name]] vault-wide by basename, and [[target\|alias]]
# (escaped pipe in tables) resolves to `target`. Both must be honoured here.
names = set()
for root, _, files in os.walk("/vault"):
    for f in files:
        if f.endswith(".md"):
            names.add(f[:-3])
bad = []
for root, _, files in os.walk(base):
    for f in files:
        if not f.endswith(".md"):
            continue
        p = os.path.join(root, f)
        txt = open(p).read()
        for m in re.finditer(r"\[\[([^\]|#]+)", txt):
            tgt = m.group(1).strip().rstrip("\\").strip()
            if tgt.startswith("http"):
                continue
            # resolve relative to file dir, then against vault root,
            # then Obsidian-style vault-wide basename match
            cands = []
            t0 = tgt if tgt.endswith(".md") else tgt + ".md"
            cands.append(os.path.normpath(os.path.join(root, t0)))
            cands.append(os.path.normpath(os.path.join("/vault", t0)))
            if os.path.basename(tgt) in names:
                continue
            if not any(os.path.exists(c) for c in cands):
                bad.append((os.path.relpath(p, base), tgt))
print("broken links:", len(bad))
for b in bad:
    print(" ", b[0], "->", b[1])
