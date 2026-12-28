#!/bin/sh
# Launch Playwright's headless WebKit with the locally staged codec libraries.
# Playwright's own wrapper resets LD_LIBRARY_PATH, so this replaces it (see
# frontend/playwright.config.ts and scripts/setup-webkit-libs.sh).
M="$ORIMIRU_WEBKIT_DIR/minibrowser-wpe"
export WEBKIT_EXEC_PATH="$M/bin" WEBKIT_INJECTED_BUNDLE_PATH="$M/lib" WEBKIT_INSPECTOR_RESOURCES_PATH="$M/share"
export LD_LIBRARY_PATH="$M/lib:$M/sys/lib:$ORIMIRU_WEBKIT_LIBS/lib"
export GST_PLUGIN_PATH="$ORIMIRU_WEBKIT_LIBS/gst-plugins"
WEBKIT_FORCE_COMPLEX_TEXT=1 exec "$M/bin/MiniBrowser" "$@"
