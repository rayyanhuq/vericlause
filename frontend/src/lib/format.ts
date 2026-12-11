export function humanize(value: string): string {
  const s = value.replace(/_/g, ' ').trim();
  return s ? s.charAt(0).toUpperCase() + s.slice(1) : s;
}

export function formatDays(n: number | null | undefined): string {
  if (n === null || n === undefined) return 'Not specified';
  return `${n} ${n === 1 ? 'day' : 'days'}`;
}

export function formatMs(n: number): string {
  return n >= 1000 ? `${(n / 1000).toFixed(2)} s` : `${Math.round(n)} ms`;
}
