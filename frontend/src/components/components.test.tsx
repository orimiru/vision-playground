import { render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { beforeAll, describe, expect, it } from 'vitest'
import { hasContact } from '@/config/site'
import { initI18n } from '@/i18n'
import { ContactSection } from './ContactSection'
import { clientToImage } from './ImageStage'
import { InferenceModeBadge } from './InferenceModeBadge'

beforeAll(() => {
  initI18n('en')
})

describe('ContactSection', () => {
  it('shows no links and no invented address when contact is unset', () => {
    render(<ContactSection contact={{}} />, { wrapper: MemoryRouter })
    expect(screen.getByTestId('no-contact')).toBeInTheDocument()
    expect(screen.queryAllByRole('link')).toHaveLength(0)
    expect(document.body.innerHTML).not.toMatch(/mailto:|@/)
  })
  it('links every intent to the configured email with a subject', () => {
    render(<ContactSection demoTitle="Count Anything" contact={{ email: 'hello@example.org' }} />, { wrapper: MemoryRouter })
    const links = screen.getAllByRole('link')
    expect(links).toHaveLength(4)
    expect(links[0]!.getAttribute('href')).toMatch(/^mailto:hello@example\.org\?subject=.*Count%20Anything/)
  })
  it('hasContact', () => {
    expect(hasContact({})).toBe(false)
    expect(hasContact({ github: 'https://github.com/x' })).toBe(true)
  })
})

describe('InferenceModeBadge', () => {
  it('names the mode explicitly', () => {
    render(<InferenceModeBadge mode="precomputed" withHint />)
    expect(screen.getByText('Precomputed AI Results')).toBeInTheDocument()
    expect(screen.getByText(/No model is running right now/)).toBeInTheDocument()
  })
})

describe('clientToImage', () => {
  it('maps through a zoomed and panned layer rect', () => {
    // 400x300 image shown at 2x in a 200x150 stage, panned by (-100, -50)
    const rect = { left: 10 - 100, top: 20 - 50, width: 400, height: 300 }
    expect(clientToImage(10, 20, rect, 400, 300)).toEqual({ x: 100, y: 50 })
    expect(clientToImage(210, 170, rect, 400, 300)).toEqual({ x: 300, y: 200 })
  })
})
