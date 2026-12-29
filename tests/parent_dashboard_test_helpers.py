def follow_page_link(at, area, title):
    link = next(link.proto for link in area.get("page_link") if link.proto.label == title)
    # AppTest.switch_page hashes the filename, but this app sets explicit URL paths.
    at._page_hash = link.page_script_hash
    return at.run()


def notification_expanders(at):
    """The page's notification expanders (expandable blocks with an icon), in page order.

    Before Streamlit 1.66 the test tree reported an st.expander with an icon as a "status" block.
    From 1.66 it is an "expander", and "status" means st.status only, so both types are read.
    """
    return [block for block in (*at.get("status"), *at.get("expander")) if block.proto.icon]
