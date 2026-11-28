from sendai_mapper.framework import parse_framework, split_paragraphs, split_items

SAMPLE = """
1. The first paragraph mentions 2015 and 3 things.
2. Second.
18. To support the assessment of global progress, seven global targets have been agreed:
(a) Substantially reduce global disaster mortality by 2030;
(b) Substantially reduce the number of affected people;
(c) Reduce direct disaster economic loss;
(d) Substantially reduce disaster damage to critical infrastructure;
(e) Substantially increase the number of countries with strategies;
(f) Substantially enhance international cooperation;
(g) Substantially increase the availability of early warning systems.
24. To achieve this, it is important:
(a) To promote the collection, analysis, management and use of relevant data; and
(b) To encourage the use of baseline values (see paragraph (a) above);
25. Global and regional:
(a) To enhance the development of methodologies;
"""

def test_paragraph_order_rejects_out_of_sequence_numbers():
    paras = split_paragraphs("1. Alpha 2015.\n3. Skipped.\n2. Beta.\n")
    assert set(paras) == {1, 2}

def test_items_in_alphabetical_sequence_only():
    items = split_items("intro (a) First one; (c) not next; (b) Second (a) back-ref; ")
    assert [l for l, _ in items] == ["a", "b"]

def test_parse_sample():
    # paragraphs must be consecutive from 1, so fill the gap
    filler = "".join(f"{n}. Filler.\n" for n in range(3, 18))
    filler2 = "".join(f"{n}. Filler.\n" for n in range(19, 24))
    text = SAMPLE.replace("18. To", filler + "18. To").replace("24. To", filler2 + "24. To")
    items = parse_framework(text)
    ids = [i.id for i in items]
    assert ids[:7] == [f"T-{c}" for c in "abcdefg"]
    assert "P1-24a" in ids and "P1-24b" in ids and "P1-25a" in ids
    a = next(i for i in items if i.id == "P1-24a")
    assert a.level == "national_local" and a.priority == 1
    assert a.text.startswith("To promote the collection")
