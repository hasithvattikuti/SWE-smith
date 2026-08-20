"""
Mine real bug-fix commits from a local git clone and produce knowledge-hub
bug documents (symptom / root cause / fix / correctness assessment).

Unlike swesmith.bug_gen.mirror (GitHub API + org mirrors + Docker, and which
*reverses* fixes into bugs), this package is read-only over a local clone and
*explains* fixes. See `python -m swesmith.bug_gen.knowledge --help`.
"""
