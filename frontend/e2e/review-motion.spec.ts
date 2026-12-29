import { expect, test } from '@playwright/test'

// Visual check of the in-browser pose model on the sample clip:
// REVIEW=1 make e2e ARGS="review-motion --project=desktop-chromium --project=mobile-webkit"
test.skip(!process.env.REVIEW, 'set REVIEW=1')

test('review motion-coach sample video', async ({ page, browserName }, info) => {
  test.setTimeout(120_000)
  await page.goto('./playground/motion-coach')
  await page.getByTestId('mc-start').click()
  const root = page.getByTestId('mc-root')
  await expect(root).toHaveAttribute('data-run', 'running', { timeout: 45_000 })
  await expect(root).toHaveAttribute('data-pose', '1', { timeout: 30_000 })
  if (browserName === 'chromium') await expect(page.getByTestId('mc-reps-squat')).toHaveText(/^[1-9]/, { timeout: 40_000 })
  else await page.waitForTimeout(4000)
  console.log(`motion-coach ${info.project.name}: squat reps=${await page.getByTestId('mc-reps-squat').textContent()} angles=${(await page.getByTestId('mc-angles').textContent())?.slice(0, 80)}`)
  await root.screenshot({ path: `../outputs/motion-coach/review-${info.project.name}.png` })
})
