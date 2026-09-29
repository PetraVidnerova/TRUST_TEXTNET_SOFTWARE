"""
Prove every enabled representation array, and the coupling matrix, against the
canonical corpus.

Each array writer (embed_specter2.py, embed_tfidf.py, compute_coupling.py)
leaves a build record beside its array listing the paper_id sequence it was
built from.  This check compares that sequence, and the array's row count,
with the canonical corpus, and fails loudly on any divergence — listing every
one, not just the first.  An array without a build record is refused; rebuild
it with rebuild_spaces.py.  An enabled space whose array does not exist is
reported as "not built", which is not a failure.  A disabled space is not
checked.  Nothing is written.

Exit status: 0 when every built artifact is aligned, 2 otherwise.

Usage:
    uv run python3 -m corpus_network.verify_alignment
    uv run python3 -m corpus_network.verify_alignment --config other_corpus.toml
"""
import argparse
import sys

from corpus_network import corpus_config

CFG = corpus_config.load_or_exit()

from corpus_network import alignment  # noqa: E402  (after the configuration, like every script)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    corpus_config.add_config_argument(parser)
    parser.parse_args()

    report = alignment.verify(CFG)
    text = alignment.format_report(report)
    if report.ok:
        print(text)
        return
    print(text, file=sys.stderr)
    raise SystemExit(2)


if __name__ == "__main__":
    main()
