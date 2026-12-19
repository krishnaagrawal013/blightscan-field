"""Simple line icons for the page, drawn by hand on a 24 x 24 grid."""

PATHS = {
    "leaf": '<path d="M5 19C4 10 10 4 20 4c0 10-6 16-15 15z"/><path d="M5 19l9-9"/>',
    "camera": '<rect x="3" y="7" width="18" height="13" rx="3"/><path d="M8 7l2-3h4l2 3"/>'
              '<circle cx="12" cy="13.5" r="3.5"/>',
    "search": '<circle cx="11" cy="11" r="6.5"/><path d="M16 16l5 5"/>',
    "check": '<path d="M4 12.5l5 5L20 6.5"/>',
    "clock": '<circle cx="12" cy="12" r="8.5"/><path d="M12 7v5l3.5 2"/>',
    "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3M5 5l2 2M17 17l2 2M19 5l-2 2M7 17l-2 2"/>',
    "cloud": '<path d="M7 18a4 4 0 010-8 5.5 5.5 0 0110.6-1A4.5 4.5 0 0117 18z"/>',
    "fog": '<path d="M7 14a4 4 0 010-8 5.5 5.5 0 0110.6-1A4.5 4.5 0 0117 14z"/><path d="M4 18h16M7 21h10"/>',
    "rain": '<g class="c-cloud"><path d="M7 15a4 4 0 010-8 5.5 5.5 0 0110.6-1A4.5 4.5 0 0117 15z"/></g>'
            '<g class="c-rain"><path d="M8 18l-1 3M12.5 18l-1 3M17 18l-1 3"/></g>',
    "partly": '<g class="c-sun"><circle cx="9" cy="8" r="3"/><path d="M9 2v1.5M3 8h1.5M4.800 3.800l1 1M13.200 3.800l-1 1"/></g>'
              '<g class="c-cloud"><path d="M9 20a3.500 3.500 0 010-7 4.500 4.500 0 018.700-.8A4 4 0 0117.500 20z"/></g>',
    "warning": '<path d="M12 4l9 16H3z"/><path d="M12 10v4M12 17v.5"/>',
    "drop": '<path d="M12 3c3.5 4.5 6 7.800 6 11a6 6 0 01-12 0c0-3.200 2.500-6.500 6-11z"/>',
    "shield": '<path d="M12 3l8 3v6c0 4.500-3.200 7.500-8 9-4.800-1.500-8-4.500-8-9V6z"/>',
    "chip": '<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="10" y="10" width="4" height="4"/>'
            '<path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
}


def icon(name: str) -> str:
    """Inline SVG that takes the colour of the text around it."""
    return f'<svg class="icon icon-{name}" viewBox="0 0 24 24" aria-hidden="true">{PATHS[name]}</svg>'
