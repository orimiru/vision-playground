import { test } from '@playwright/test'

// Visual check of real results: REVIEW=1 make e2e ARGS="review-count --project=desktop-chromium"
test.skip(!process.env.REVIEW, 'set REVIEW=1')

// [sample, label, x, y] — tap positions in image pixels
const TAPS: Array<[string, string, number, number]> = [
  ['vegetable-stand', 'striped-squash', 580, 340],
  ['vegetable-stand', 'zucchini', 900, 380],
  ['vegetable-stand', 'pattypan', 160, 320],
  ['push-pins', 'red-pin', 480, 400],
  ['tools', 'wrench', 189, 521],
  ['tools', 'clamp', 505, 520],
  ['tools', 'screwdriver', 141, 740],
  ['push-pins', 'blue-pin', 640, 410],
]

for (const [sample, label, x, y] of TAPS)
  test(`review ${sample} ${label}`, async ({ page }, info) => {
    await page.goto(`./playground/count-anything?sample=${sample}`)
    const stage = page.getByTestId('image-stage')
    await stage.waitFor()
    await page.getByTestId('hint').waitFor()
    const [w, h] = await page.locator('[data-testid=overlay]').evaluate((c: HTMLCanvasElement) => [c.width, c.height])
    await stage.scrollIntoViewIfNeeded()
    const box = (await stage.boundingBox())!
    const vp = page.viewportSize()!
    console.log(`  stage box y=${Math.round(box.y)}..${Math.round(box.y + box.height)} viewport h=${vp.height} tap y=${Math.round(box.y + (y / h!) * box.height)}`)
    await page.mouse.click(box.x + (x / w!) * box.width, box.y + (y / h!) * box.height)
    await page.waitForTimeout(200)
    const count = await page.getByTestId('count').textContent()
    const thr = await page.getByRole('slider').inputValue()
    console.log(`${sample}/${label}: count=${count} threshold=${thr}`)
    await stage.screenshot({ path: `../outputs/count-anything/review-${info.project.name}-${sample}-${label}.png` })
  })
