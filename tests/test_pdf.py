from ragdocs.pdf import Page, strip_running_lines


def test_strip_running_lines_removes_headers_and_numbered_footers():
    pages = [
        Page(n, f"Official Journal\nArticle {n + 10}\nBody text {'abcdef'[n - 1]}.\nPage {n}/6")
        for n in range(1, 7)
    ]
    cleaned = strip_running_lines(pages)
    for page in cleaned:
        lines = page.text.splitlines()
        assert "Official Journal" not in lines
        assert not any(line.startswith("Page ") for line in lines)
        # Headings differ only in their number, but they are content and must stay.
        assert f"Article {page.number + 10}" in lines
        assert f"Body text {'abcdef'[page.number - 1]}." in lines


def test_strip_running_lines_catches_alternating_odd_and_even_headers():
    pages = [Page(n, ("Odd header" if n % 2 else "Even header") + f"\ntext {chr(96 + n)}") for n in range(1, 11)]
    assert [p.text for p in strip_running_lines(pages)] == [f"text {chr(96 + n)}" for n in range(1, 11)]


def test_strip_running_lines_leaves_short_documents_alone():
    pages = [Page(1, "Header\nA"), Page(2, "Header\nB")]
    assert strip_running_lines(pages) == pages


def test_read_pdf_on_the_ai_act(ai_act_pages):
    assert len(ai_act_pages) == 144
    assert ai_act_pages[50].text.startswith("Article 4\nAI literacy")  # page 51
    assert "35 000 000" in ai_act_pages[114].text  # page 115, Article 99(3)
    # The superscript in "10²⁵ floating point operations" survives as 10^25 instead of becoming "1025",
    # while ordinary numbers such as "Regulation (EU) No 1025/2012" stay as they are.
    assert "greater than 10^25." in " ".join(ai_act_pages[82].text.split())  # page 83, Article 51(2)
    assert "No 1025/2012" in " ".join(ai_act_pages[47].text.split())  # page 48
    assert sum(page.text.count("^") for page in ai_act_pages) == 1
    for page in ai_act_pages:
        # The running footer "ELI: http://data.europa.eu/eli/reg/2024/1689/oj 51/144" is gone.
        assert f"{page.number}/144" not in page.text
        assert "OJ L, 12.7.2024 EN" not in page.text.splitlines()
