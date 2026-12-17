import { useCallback, useEffect, useRef, useState } from 'react'
import type { FormEvent, ReactNode } from 'react'

const API = ((import.meta.env.VITE_API_URL as string | undefined) ?? 'http://localhost:8000').replace(/\/$/, '')

type TxType = 'TRANSFER' | 'CASH_OUT' | 'CASH_IN' | 'PAYMENT' | 'DEBIT'
const TYPES: TxType[] = ['TRANSFER', 'CASH_OUT', 'CASH_IN', 'PAYMENT', 'DEBIT']

interface Form {
  type: TxType
  step: string
  amount: string
  oldbalanceOrg: string
  newbalanceOrig: string
  oldbalanceDest: string
  newbalanceDest: string
}
interface Reason {
  feature: string
  value: number
  impact: number
  direction: 'raises_risk' | 'lowers_risk'
  explanation: string
}
interface Prediction {
  fraud_probability: number | null
  decision: 'flag' | 'approve'
  threshold: number
  in_scope: boolean
  note: string | null
  top_reasons: Reason[]
}
interface Health {
  trained_at: string | null
  data_source: string | null
}
interface HistoryRow {
  id: number
  type: TxType
  amount: number
  p: number | null
  decision: 'flag' | 'approve'
}

const PRESETS: Record<string, Form> = {
  'Everyday transfer': { type: 'TRANSFER', step: '14', amount: '25000', oldbalanceOrg: '180000', newbalanceOrig: '155000', oldbalanceDest: '60000', newbalanceDest: '85000' },
  'Account drained': { type: 'TRANSFER', step: '3', amount: '450000', oldbalanceOrg: '450000', newbalanceOrig: '0', oldbalanceDest: '0', newbalanceDest: '0' },
  'Full cash-out': { type: 'CASH_OUT', step: '4', amount: '310000', oldbalanceOrg: '310000', newbalanceOrig: '0', oldbalanceDest: '0', newbalanceDest: '0' },
  'Card payment': { type: 'PAYMENT', step: '20', amount: '1200', oldbalanceOrg: '9000', newbalanceOrig: '7800', oldbalanceDest: '0', newbalanceDest: '0' },
}

const NUMERIC: [keyof Form, string][] = [
  ['step', 'Hour'], ['amount', 'Amount'],
  ['oldbalanceOrg', 'Sender balance before'], ['newbalanceOrig', 'Sender balance after'],
  ['oldbalanceDest', 'Receiver balance before'], ['newbalanceDest', 'Receiver balance after'],
]

const money = new Intl.NumberFormat('en-IN', { maximumFractionDigits: 2 })
const pct = (p: number) => `${(p * 100).toFixed(p < 0.01 ? 2 : 1)}%`

function toPayload(f: Form): { payload?: Record<string, number | string>; error?: string } {
  const bad: string[] = []
  const out: Record<string, number> = {}
  for (const [key, label] of NUMERIC) {
    const raw = f[key].trim()
    const value = Number(raw)
    if (raw === '' || !Number.isFinite(value) || value < 0) bad.push(label)
    else out[key] = value
  }
  if (!bad.length && (!Number.isInteger(out.step) || out.step < 1)) bad.push('Hour (a whole number, 1 or more)')
  if (bad.length) return { error: `Fix these fields (numbers of 0 or more): ${bad.join(', ')}.` }
  return { payload: { type: f.type, ...out } }
}

async function postPredict(payload: object): Promise<Prediction> {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), 30_000)
  try {
    const res = await fetch(`${API}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: controller.signal,
    })
    if (!res.ok) throw new Error(`The API answered with status ${res.status}.`)
    return (await res.json()) as Prediction
  } finally {
    clearTimeout(timer)
  }
}

function describe(err: unknown): string {
  if (err instanceof Error && err.message.startsWith('The API answered')) return err.message
  return `Can't reach the API at ${API}. Start it with "python -m uvicorn api.main:app", or wait a minute if it is hosted on a free plan and waking up.`
}

const inputClass =
  'w-full rounded-lg border border-line bg-white px-3 py-2 text-[15px] text-ink placeholder:text-muted/60'

function Field({ id, label, children }: { id: string; label: string; children: ReactNode }) {
  return (
    <div>
      <label htmlFor={id} className="mb-1 block text-sm font-medium text-muted">{label}</label>
      {children}
    </div>
  )
}

function NumberField({ id, label, value, onChange }: { id: string; label: string; value: string; onChange: (v: string) => void }) {
  return (
    <Field id={id} label={label}>
      <input id={id} type="number" min="0" step="any" inputMode="decimal" className={inputClass}
        value={value} onChange={(e) => onChange(e.target.value)} />
    </Field>
  )
}

function Gauge({ p, threshold, flagged }: { p: number; threshold: number; flagged: boolean }) {
  const [width, setWidth] = useState(0)
  useEffect(() => {
    const id = requestAnimationFrame(() => setWidth(Math.max(p * 100, 1)))
    return () => cancelAnimationFrame(id)
  }, [p])
  return (
    <div>
      <div className="relative h-3 rounded-full bg-line/60" role="img"
        aria-label={`Fraud probability ${pct(p)}, flag line at ${pct(threshold)}`}>
        <div className={`h-full rounded-full transition-[width] duration-500 motion-reduce:transition-none ${flagged ? 'bg-risk' : 'bg-safe'}`}
          style={{ width: `${width}%` }} />
        <div className="absolute -top-1.5 h-6 w-0.5 rounded bg-ink" style={{ left: `${threshold * 100}%` }} />
      </div>
      <div className="mt-2 flex justify-between text-xs text-muted">
        <span>0%</span>
        <span>The black tick is the flag line, {pct(threshold)}</span>
        <span>100%</span>
      </div>
    </div>
  )
}

function Reasons({ reasons }: { reasons: Reason[] }) {
  const max = Math.max(...reasons.map((r) => Math.abs(r.impact)), 0.001)
  return (
    <div>
      <h3 className="text-base font-semibold">Why the model decided this</h3>
      <ul className="mt-3 space-y-3">
        {reasons.map((r) => {
          const up = r.direction === 'raises_risk'
          const w = (Math.abs(r.impact) / max) * 50
          return (
            <li key={r.feature}>
              <div className="flex justify-between gap-3 text-sm">
                <span>{r.explanation}</span>
                <span className={`shrink-0 font-semibold ${up ? 'text-risk' : 'text-safe'}`}>
                  {up ? '+' : '−'}{Math.abs(r.impact).toFixed(2)}
                </span>
              </div>
              <div className="relative mt-1 h-2 rounded bg-line/50">
                <div className="absolute inset-y-0 left-1/2 w-px bg-line" />
                <div className={`absolute inset-y-0 rounded ${up ? 'bg-risk' : 'bg-safe'}`}
                  style={up ? { left: '50%', width: `${w}%` } : { right: '50%', width: `${w}%` }} />
              </div>
            </li>
          )
        })}
      </ul>
      <p className="mt-3 text-xs text-muted">
        SHAP impact in log-odds. Bars to the right push the fraud score up, bars to the left push it down.
      </p>
    </div>
  )
}

function ResultPanel({ r, stale }: { r: Prediction; stale: boolean }) {
  if (!r.in_scope) {
    return (
      <div className="rounded-xl border border-line bg-white p-6">
        <h2 className="text-2xl font-bold tracking-tight">Approved without scoring</h2>
        <p className="mt-2 text-muted">{r.note}</p>
      </div>
    )
  }
  const flagged = r.decision === 'flag'
  const p = r.fraud_probability ?? 0
  return (
    <div className={`rounded-xl border border-line bg-white p-6 transition-opacity ${stale ? 'opacity-50' : ''}`}>
      <div className={`rounded-lg border px-4 py-3 ${flagged ? 'border-risk/40 bg-risk-soft text-risk' : 'border-safe/40 bg-safe-soft text-safe'}`}>
        <h2 className="text-2xl font-bold tracking-tight">{flagged ? 'Flag for review' : 'Approve'}</h2>
        <p className="text-sm">{flagged ? 'The score is at or above the flag line.' : 'The score is below the flag line.'}</p>
      </div>
      {stale && <p className="mt-3 text-sm font-medium text-muted">You changed the inputs. Check the transaction again for a new result.</p>}
      <div className="mt-6">
        <p className="text-sm font-medium text-muted">Fraud probability</p>
        <p className="mb-4 text-5xl font-bold tracking-tight">{pct(p)}</p>
        <Gauge p={p} threshold={r.threshold} flagged={flagged} />
      </div>
      <hr className="my-6 border-line" />
      <Reasons reasons={r.top_reasons} />
    </div>
  )
}

export default function App() {
  const [form, setForm] = useState<Form>(PRESETS['Everyday transfer'])
  const [preset, setPreset] = useState('Everyday transfer')
  const [result, setResult] = useState<Prediction | null>(null)
  const [stale, setStale] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [history, setHistory] = useState<HistoryRow[]>([])
  const [health, setHealth] = useState<Health | null>(null)
  const [status, setStatus] = useState<'checking' | 'online' | 'offline'>('checking')
  const nextId = useRef(1)

  const loadHealth = useCallback(async () => {
    setStatus('checking')
    try {
      const res = await fetch(`${API}/health`)
      if (!res.ok) throw new Error('bad status')
      setHealth((await res.json()) as Health)
      setStatus('online')
    } catch {
      setStatus('offline')
    }
  }, [])
  useEffect(() => { void loadHealth() }, [loadHealth])

  const edit = <K extends keyof Form>(key: K, value: Form[K]) => {
    setForm((f) => ({ ...f, [key]: value }))
    setPreset('')
    setStale(true)
  }
  const pick = (name: string) => {
    setForm(PRESETS[name]); setPreset(name); setResult(null); setStale(false); setError(null)
  }

  async function check(e: FormEvent) {
    e.preventDefault()
    const { payload, error: message } = toPayload(form)
    if (!payload) { setError(message ?? 'Check the inputs.'); return }
    setError(null)
    setLoading(true)
    try {
      const r = await postPredict(payload)
      setResult(r)
      setStale(false)
      setHistory((h) => [{ id: nextId.current++, type: form.type, amount: Number(form.amount), p: r.fraud_probability, decision: r.decision }, ...h].slice(0, 6))
      if (status !== 'online') void loadHealth()
    } catch (err) {
      setError(describe(err))
    } finally {
      setLoading(false)
    }
  }

  const emptied = form.oldbalanceOrg.trim() !== '' && Number(form.oldbalanceOrg) > 0 && form.newbalanceOrig.trim() !== '' && Number(form.newbalanceOrig) === 0
  const untouched = form.oldbalanceDest.trim() !== '' && form.newbalanceDest.trim() !== '' && Number(form.oldbalanceDest) === 0 && Number(form.newbalanceDest) === 0

  return (
    <div className="min-h-screen">
      <header className="border-b border-line bg-white">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-5 py-4">
          <div>
            <h1 className="text-xl font-bold tracking-tight">Fraud check</h1>
            <p className="text-sm text-muted">Mobile-money transfers scored by an XGBoost model trained on PaySim</p>
          </div>
          <div className="text-sm sm:text-right" aria-live="polite">
            <p className="flex items-center gap-2 sm:justify-end">
              <span className={`inline-block h-2.5 w-2.5 rounded-full ${status === 'online' ? 'bg-safe' : status === 'offline' ? 'bg-risk' : 'bg-line'}`} />
              <span className="font-medium">{status === 'online' ? 'API online' : status === 'offline' ? 'API offline' : 'Checking API'}</span>
              {status === 'offline' && <button type="button" onClick={() => void loadHealth()} className="font-semibold text-brand underline">Retry</button>}
            </p>
            {status === 'online' && health && (
              <p className="text-xs text-muted">{health.data_source ?? 'Unknown data'}{health.trained_at ? `, trained ${new Date(health.trained_at).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' })}` : ''}</p>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto grid max-w-6xl gap-6 px-5 py-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.05fr)]">
        <form onSubmit={check} className="h-fit rounded-xl border border-line bg-white p-6" noValidate>
          <h2 className="text-lg font-semibold">Transaction</h2>
          <div className="mt-3 flex flex-wrap gap-2" role="group" aria-label="Load an example">
            {Object.keys(PRESETS).map((name) => (
              <button key={name} type="button" onClick={() => pick(name)} aria-pressed={preset === name}
                className={`rounded-full border px-3 py-1.5 text-sm font-medium ${preset === name ? 'border-brand bg-brand text-white' : 'border-line bg-white text-ink hover:border-brand'}`}>
                {name}
              </button>
            ))}
          </div>

          <div className="mt-5 grid gap-4 sm:grid-cols-3">
            <Field id="type" label="Type">
              <select id="type" className={inputClass} value={form.type} onChange={(e) => edit('type', e.target.value as TxType)}>
                {TYPES.map((t) => <option key={t}>{t}</option>)}
              </select>
            </Field>
            <NumberField id="amount" label="Amount" value={form.amount} onChange={(v) => edit('amount', v)} />
            <NumberField id="step" label="Hour (step)" value={form.step} onChange={(v) => edit('step', v)} />
          </div>

          <fieldset className="mt-6">
            <legend className="text-sm font-semibold">Sender account</legend>
            <div className="mt-2 grid gap-4 sm:grid-cols-2">
              <NumberField id="oldbalanceOrg" label="Balance before" value={form.oldbalanceOrg} onChange={(v) => edit('oldbalanceOrg', v)} />
              <NumberField id="newbalanceOrig" label="Balance after" value={form.newbalanceOrig} onChange={(v) => edit('newbalanceOrig', v)} />
            </div>
            {emptied && <p className="mt-2 text-sm font-medium text-risk">This transaction empties the sender's account.</p>}
          </fieldset>

          <fieldset className="mt-6">
            <legend className="text-sm font-semibold">Receiver account</legend>
            <div className="mt-2 grid gap-4 sm:grid-cols-2">
              <NumberField id="oldbalanceDest" label="Balance before" value={form.oldbalanceDest} onChange={(v) => edit('oldbalanceDest', v)} />
              <NumberField id="newbalanceDest" label="Balance after" value={form.newbalanceDest} onChange={(v) => edit('newbalanceDest', v)} />
            </div>
            {untouched && <p className="mt-2 text-sm font-medium text-risk">The receiver's balance is zero before and after.</p>}
          </fieldset>

          {error && <p role="alert" className="mt-5 rounded-lg border border-risk/40 bg-risk-soft px-3 py-2 text-sm text-risk">{error}</p>}

          <button type="submit" disabled={loading}
            className="mt-6 w-full rounded-lg bg-brand px-5 py-3 font-semibold text-white hover:bg-[#162d57] disabled:opacity-60 sm:w-auto">
            {loading ? 'Checking…' : 'Check transaction'}
          </button>
        </form>

        <div className="space-y-6">
          <section aria-live="polite" aria-label="Result">
            {result ? <ResultPanel r={result} stale={stale} /> : (
              <div className="rounded-xl border border-dashed border-line bg-white/60 p-6">
                <h2 className="text-lg font-semibold">No result yet</h2>
                <p className="mt-1 text-muted">Load an example or enter a transaction, then choose Check transaction. Try "Account drained" to see a flag.</p>
              </div>
            )}
          </section>

          {history.length > 0 && (
            <section className="rounded-xl border border-line bg-white p-6">
              <h2 className="text-lg font-semibold">Recent checks</h2>
              <div className="mt-3 overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="text-muted">
                    <tr><th className="pb-2 font-medium">Type</th><th className="pb-2 text-right font-medium">Amount</th><th className="pb-2 text-right font-medium">Probability</th><th className="pb-2 pl-4 font-medium">Decision</th></tr>
                  </thead>
                  <tbody>
                    {history.map((h) => (
                      <tr key={h.id} className="border-t border-line">
                        <td className="py-2">{h.type}</td>
                        <td className="py-2 text-right">{money.format(h.amount)}</td>
                        <td className="py-2 text-right">{h.p === null ? 'Not scored' : pct(h.p)}</td>
                        <td className={`py-2 pl-4 font-semibold ${h.decision === 'flag' ? 'text-risk' : 'text-safe'}`}>{h.decision === 'flag' ? 'Flag' : 'Approve'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </div>
      </main>

      <footer className="mx-auto max-w-6xl px-5 pb-10 text-xs text-muted">
        Demo on simulated PaySim data. Not for real payment decisions.
      </footer>
    </div>
  )
}
