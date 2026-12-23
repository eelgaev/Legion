Temporary, for #1467: KL of prompt settings. Not for merging; the branch goes once the numbers are in.

`corpus.jsonl` (32 short texts) and `corpus-long.jsonl` (12 of 2.5K-9.8K tokens): replies of language models with made-up
names, excerpts of Legion's docs and sources, and of Python's standard library (PSF licence).

    tfp.py URL TOKEN MODEL CORPUS.jsonl OUT/tf.jsonl    # MODEL m: Legion, any other name: vLLM
    ana.py REF_DIR ARM_DIR... --paired A B              # each directory holds tf.jsonl
