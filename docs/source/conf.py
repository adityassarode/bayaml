"""Sphinx configuration for the Bayaml guides."""

project = "Bayaml"
author = "Aditya Sarode"
copyright = "2026, Aditya Sarode"
extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.viewcode"]
html_theme = "furo"
html_theme_options = {"navigation_with_keys": True}
templates_path = ["_templates"]
html_title = "Bayaml"
html_short_title = "Bayaml"

extensions += [
    "sphinx_design",
    "sphinx_copybutton",
    "sphinx_sitemap",
    "sphinxext.opengraph",
]
html_baseurl = "https://adityassarode.github.io/bayaml/"
html_static_path = ["_static"]
html_extra_path = ["_extra"]
html_css_files = ["brand.css"]
html_logo = "_static/bayaml.png"
html_favicon = "_static/bayaml.png"
html_theme_options.update(
    {
        "source_repository": "https://github.com/adityassarode/bayaml/",
        "source_branch": "main",
        "source_directory": "docs/source/",
        "light_css_variables": {
            "color-brand-primary": "#144db5",
            "color-brand-content": "#0d509c",
        },
        "dark_css_variables": {
            "color-brand-primary": "#70f2d4",
            "color-brand-content": "#87c9ff",
        },
    }
)
sitemap_url_scheme = "{link}"
ogp_site_url = html_baseurl
ogp_site_name = "Bayaml"
ogp_image = (
    "https://raw.githubusercontent.com/adityassarode/bayaml/main/media/bayaml-docs.png"
)
ogp_image_alt = (
    "Bayaml documentation for machine learning experiments with scikit-learn"
)
ogp_enable_meta_description = True
ogp_description_length = 160
