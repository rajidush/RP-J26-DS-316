"""Learned fusion: one small trained model in place of the hand-set rules that join C2's signals.

The training side. The app keeps today's rules until the fusion passes every rule in
`evaluation/fusion_rules.py` on a test set written and labelled by other people.

    data.py      messages and labels, with near copies of checking messages removed -> data/fusion/
    record.py    each message typed, read from a screenshot and heard as speech -> every signal, numbers only
    methods.py   the methods compared: single models, average, today's rules, logistic, gated fusion
    compare.py   cross-validated training, then one table on the checking messages
"""
