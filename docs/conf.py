project = "ostrich"
extensions = ["sphinx.ext.autodoc", "sphinx.ext.viewcode"]
html_theme = "alabaster"
html_show_copyright = False
# no "Page source" link in the footer
html_show_sourcelink = False

html_static_path = ["_static"]
html_favicon = "_static/favicon.svg"
# linked with a hash of its content (?v=...), so the browser loads it again after every change
html_css_files = ["sidebar.css"]
# wider than the defaults (220px and 940px), so the section names fit at the size of the text,
# with the 20px padding of the sidebar on each side (sidebar.css)
# show_powered_by: no "Powered by Sphinx & Alabaster" in the footer
html_theme_options = {"sidebar_width": "300px", "page_width": "1040px", "show_powered_by": False}

# the sidebar has only the contents of the page, see _templates/contents.html
templates_path = ["_templates"]
html_sidebars = {"**": ["contents.html"]}


def _sections_only(app, pagename, templatename, context, doctree):
    # the page's table of contents is a list with one item, the page title, and the sections nested in it:
    #   <ul><li><a href="#">ostrich</a><ul> sections </ul></li></ul>
    # the sidebar shows only the inner list of sections
    toc = context.get("toc", "")
    start = toc.find("<ul>", toc.find("</a>"))
    end = toc.rfind("</ul>", 0, toc.rfind("</ul>"))
    context["toc"] = toc[start : end + len("</ul>")] if start != -1 else ""


def setup(app):
    app.connect("html-page-context", _sections_only)
