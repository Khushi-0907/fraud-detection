import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import App from './App'

const flagged = {
  fraud_probability: 0.9917, decision: 'flag', threshold: 0.02, in_scope: true, note: null,
  top_reasons: [
    { feature: 'drainsAccount', value: 1, impact: 2.76, direction: 'raises_risk', explanation: "Transaction empties the sender's account" },
    { feature: 'hourOfDay', value: 3, impact: -0.2, direction: 'lowers_risk', explanation: 'Time of day' },
  ],
}
const outOfScope = {
  fraud_probability: null, decision: 'approve', threshold: 0.02, in_scope: false,
  note: 'PAYMENT transactions are out of scope.', top_reasons: [],
}

function mockApi(prediction: object | 'down') {
  vi.stubGlobal('fetch', vi.fn(async (url: string) => {
    if (prediction === 'down') throw new TypeError('Failed to fetch')
    if (url.endsWith('/health')) {
      return new Response(JSON.stringify({ trained_at: '2026-12-17T13:37:58+00:00', data_source: 'PaySim (real): paysim.csv' }))
    }
    return new Response(JSON.stringify(prediction))
  }))
}

const click = (name: string) => fireEvent.click(screen.getByRole('button', { name }))

afterEach(() => { cleanup(); vi.unstubAllGlobals() })

describe('Fraud check UI', () => {
  it('shows the verdict, probability and reasons for a flagged transaction', async () => {
    mockApi(flagged)
    render(<App />)
    expect(await screen.findByText('API online')).toBeTruthy()
    click('Account drained')
    click('Check transaction')
    expect(await screen.findByText('Flag for review')).toBeTruthy()
    expect(screen.getAllByText('99.2%')).toHaveLength(2) // big number + recent-checks row
    expect(screen.getByText("Transaction empties the sender's account")).toBeTruthy()
    expect(screen.getByText('Recent checks')).toBeTruthy()
  })

  it('explains out-of-scope transaction types', async () => {
    mockApi(outOfScope)
    render(<App />)
    click('Card payment')
    click('Check transaction')
    expect(await screen.findByText('Approved without scoring')).toBeTruthy()
  })

  it('tells the user when the API is unreachable', async () => {
    mockApi('down')
    render(<App />)
    expect(await screen.findByText('API offline')).toBeTruthy()
    click('Check transaction')
    expect((await screen.findByRole('alert')).textContent).toContain("Can't reach the API")
  })

  it('rejects an empty amount before calling the API', async () => {
    mockApi(flagged)
    render(<App />)
    fireEvent.change(screen.getByLabelText('Amount'), { target: { value: '' } })
    click('Check transaction')
    expect((await screen.findByRole('alert')).textContent).toContain('Amount')
  })
})
