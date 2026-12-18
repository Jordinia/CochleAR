import re
BASE = "/vault/20-courses/2026-fall/Artificial Intelligence and Intelligent Medicine/project/research/gamma-knife/"

def fix(rel, pairs):
    p = BASE + rel
    t = open(p).read()
    o = t
    for a, b in pairs:
        t = t.replace(a, b)
    if t != o:
        open(p, "w").write(t)
        print("fixed", rel)
    else:
        print("no change", rel)

fix("research-question.md", [("[[../datasets/", "[[datasets/"), ("[[../foundations/", "[[foundations/"),
    ("[[../planning/", "[[planning/"), ("[[../literature/", "[[literature/"),
    ("[[../methods/", "[[methods/"), ("[[../evaluation/", "[[evaluation/")])
fix("glossary.md", [("evaluation/metric-suite", "evaluation/metrics-suite"),
    ("literature/gamma-knife-dose-prediction", "literature/literature-comparison-matrix"),
    ("literature/anatomical-conditioning", "literature/literature-comparison-matrix"),
    ("literature/radiotherapy-dose-prediction", "literature/literature-comparison-matrix")])
fix("literature/literature-comparison-matrix.md", [("../methods/interpretability-plan", "../evaluation/interpretability-plan")])
fix("foundations/radiation-oncology.md", [("../literature/gamma-knife-dose-prediction", "../literature/literature-comparison-matrix")])
fix("foundations/medical-anatomy.md", [("../literature/losses-and-metrics", "../evaluation/metrics-suite")])
fix("foundations/gamma-knife-technology.md", [("../evaluation/metric-suite", "../evaluation/metrics-suite")])
fix("foundations/vestibular-schwannoma.md", [("[[../../planning/gamma-knife-pivot-decision", "[[../../../planning/gamma-knife-pivot-decision")])
fix("evaluation/metrics-suite.md", [("[[../../doserad/index]]",
    "[[../../doserad/doserad-project-proposal-and-implementation-plan-20261023|DoseRAD historical work]]")])
fix("planning/aiim-rubric-alignment.md", [("[[../foundations/*]]", "[[../foundations/medical-anatomy|foundations notes]]")])
fix("index.md", [("[[../doserad/index|DoseRAD2026 research]]",
    "[[../doserad/doserad-project-proposal-and-implementation-plan-20261023|DoseRAD2026 research]]")])
