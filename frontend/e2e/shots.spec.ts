import { test } from '@playwright/test'

// Visual review helper, not an assertion suite: SHOTS=1 make e2e ARGS="shots"
// writes full-page screenshots to outputs/screenshots/ for the four review sizes.
const SIZES = [
  [390, 844],
  [430, 932],
  [768, 1024],
  [1440, 900],
] as const
const PAGES = (process.env.SHOT_PAGES ?? './,./playground,./about').split(',')

test.skip(!process.env.SHOTS, 'set SHOTS=1 to capture screenshots')

for (const [w, h] of SIZES)
  for (const path of PAGES)
    test(`shot ${w}x${h} ${path}`, async ({ page }, info) => {
      await page.setViewportSize({ width: w, height: h })
      await page.goto(path)
      await page.waitForLoadState('networkidle')
      await page.waitForTimeout(Number(process.env.SHOT_WAIT ?? 600))
      const name = path.replace(/^\.\//, '').replace(/[^\w-]+/g, '_') || 'home'
      await page.screenshot({ path: `../outputs/screenshots/${info.project.name}/${name}-${w}x${h}.png`, fullPage: true })
    })
