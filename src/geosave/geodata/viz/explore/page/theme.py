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
        "overline": {
            "fontSize": 11,
            "fontWeight": 600,
            "letterSpacing": "0.06em",
            "lineHeight": 2,
        },
        "button": {"fontSize": 12, "fontWeight": 500, "textTransform": "none"},
    },
    "shape": {"borderRadius": 5},
    "components": {
        "MuiToolbar": {
            "styleOverrides": {
                "root": {"minHeight": 44, "@media (min-width:600px)": {"minHeight": 44}}
            }
        },
        "MuiTab": {
            "styleOverrides": {
                "root": {"minHeight": 34, "minWidth": 0, "padding": "6px 14px"}
            }
        },
        "MuiTabs": {"styleOverrides": {"root": {"minHeight": 34}}},
        "MuiSlider": {
            "styleOverrides": {
                "root": {"padding": "10px 0"},
                "thumb": {"width": 12, "height": 12},
            }
        },
        "MuiCardHeader": {"styleOverrides": {"root": {"padding": "8px 12px"}}},
        "MuiCardContent": {
            "styleOverrides": {
                "root": {"padding": 12, "&:last-child": {"paddingBottom": 12}}
            }
        },
    },
}


# Keep the native header colors so its controls retain their contrast.
PAGE_STYLE = {
    ".main-content": {"padding": 0},
    ".header .title": {
        "fontSize": 16,
        "fontWeight": 650,
    },
    ".sidebar": {"backgroundColor": "background.paper"},
}


# Two-line names, small secondary text and compact rows in the layer list.
MENU_STYLE = {
    ".MuiListItemText-primary": {
        "overflow": "hidden",
        "textOverflow": "ellipsis",
        "display": "-webkit-box",
        "WebkitLineClamp": 2,
        "WebkitBoxOrient": "vertical",
        "typography": "body2",
        "fontWeight": 600,
    },
    ".MuiListItemText-secondary": {"typography": "caption"},
    ".MuiListItemIcon-root": {"minWidth": 26},
    ".MuiListItemButton-root": {"padding": "4px 8px"},
    ".MuiIconButton-root": {"color": "text.secondary", "padding": "4px"},
    ".material-icons": {"fontSize": 18},
}
