from sendai_mapper.pdftext import chunk_pages, clean_page

def test_clean_joins_wrapped_lines_and_drops_page_numbers():
    t = clean_page("Risk assess-\nment is key\nfor all.\n\n12\n\nNext para")
    assert t.split("\n") == ["Risk assessment is key for all.", "Next para"]

def test_chunks_respect_size_and_pages():
    pages = [("word " * 100).strip() + "\n" + ("other " * 100).strip(), ("third " * 50).strip()]
    ps = chunk_pages("D", pages, target_words=150, max_words=260)
    assert all(len(p.text.split()) <= 260 for p in ps)
    assert ps[0].page == 1
    assert sum(len(p.text.split()) for p in ps) == 250

def test_drops_numeric_tables():
    ps = chunk_pages("D", ["1 2 3 4 5 6 7 8 9 10 " * 10])
    assert ps == []
