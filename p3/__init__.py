"""Part 3 (p3): Autonomous Patch Generation, Application & Validation Loop.

Implements structured JSON patch generation via a local coder LLM, six
mandatory pre-write hard sanity refusals, byte-for-byte snapshot management,
atomic *.ioc.tmp + os.replace writes, configurable ioc.config.yml validation,
and up to three self-correcting retry iterations with verified rollback.

Dependency rule: p3 imports from p1 and p2 (p1 <- p2 <- p3).
"""
