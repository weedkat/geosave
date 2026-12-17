"""How the explorer page looks: Material theme, stylesheets and component styles."""

# One family and three sizes: 13 px for values, 12 px for labels and
# headings, 11 px for secondary text.
FONT_FAMILY = "Inter, 'Segoe UI', Roboto, system-ui, sans-serif"

# Panel's classic HTML pane otherwise prefers the notebook editor's colors over
# the enclosing Material UI Page. These are Panel's supported design overrides.
MATERIAL_STYLESHEET = """
:host {
  --design-background-color: var(--mui-palette-background-default);
  --design-surface-color: var(--mui-palette-background-paper);
  --design-background-text-color: var(--mui-palette-text-primary);
  --design-surface-text-color: var(--mui-palette-text-primary);
  --design-primary-color: var(--mui-palette-primary-main);
  --design-primary-text-color: var(--mui-palette-primary-contrastText);
  font-family: FONT_FAMILY;
  font-size: 12px;
  line-height: 1.5;
}
""".replace("FONT_FAMILY", FONT_FAMILY)

EXPLORER_THEME = {
    "typography": {
        "fontFamily": FONT_FAMILY,
        "fontSize": 13,
        "body1": {"fontSize": 13},
        "body2": {"fontSize": 12},
        "caption": {"fontSize": 11},
        "subtitle2": {"fontSize": 12, "fontWeight": 600},
        "button": {"fontSize": 12, "fontWeight": 500, "textTransform": "none"},
    },
    "shape": {"borderRadius": 5},
    "components": {
        "MuiTooltip": {"defaultProps": {"disableInteractive": True}},
        "MuiToolbar": {
            "styleOverrides": {
                "root": {"minHeight": 44, "@media (min-width:600px)": {"minHeight": 44}}
            }
        },
        "MuiAccordionSummary": {"styleOverrides": {"root": {"minHeight": 36}}},
        "MuiAccordionDetails": {"styleOverrides": {"root": {"paddingTop": 0}}},
        "MuiTab": {
            "styleOverrides": {
                "root": {"minHeight": 34, "minWidth": 0, "padding": "3px 10px"}
            }
        },
        "MuiTabs": {"styleOverrides": {"root": {"minHeight": 34}}},
    },
}


PAGE_STYLE = {
    ".main-content": {"padding": 0},
    # Keep the right drawer below its own header toggle in inline notebooks.
    ".MuiDrawer-docked": {"zIndex": "drawer"},
    ".header": {"container": "map-header / inline-size"},
    ".header .title": {
        "fontSize": 16,
        "fontWeight": 650,
        "@container map-header (max-width: 760px)": {"display": "none"},
    },
    # Page fixes the right toggle to a contents icon. Match its two states
    # to the built-in left toggle, retaining the original buttons and labels.
    '.header button[aria-label$="contextbar"]': {
        "& svg": {"display": "none"},
        "&::before": {
            "content": '"menu"',
            "fontFamily": "Material Icons",
            "fontSize": "1.5rem",
            "lineHeight": 1,
            "transform": "scaleX(-1)",
        },
        '&[aria-label="Close contextbar"]::before': {"content": '"menu_open"'},
    },
}
