from ui.pages.my_learning import _escape_html_text


def test_student_material_html_text_is_escaped():
    value = '<script>alert("unsafe")</script>'

    escaped = _escape_html_text(value)

    assert escaped == "&lt;script&gt;alert(&quot;unsafe&quot;)&lt;/script&gt;"
    assert "<script>" not in escaped
