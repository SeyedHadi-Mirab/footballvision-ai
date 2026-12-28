import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import App from './App'

describe('startup screen', () => {
  it('renders the neutral welcome message', () => {
    render(<App />)

    expect(
      screen.getByRole('heading', { name: 'Welcome', level: 1 }),
    ).toBeInTheDocument()
    expect(
      screen.getByText('Your workspace is ready. More to come.'),
    ).toBeInTheDocument()
  })
})
