/** The same values as the chart beside it, for screen readers and for anyone who prefers a table. */
interface ChartTableProps {
  caption: string;
  columns: string[];
  rows: (string | number)[][];
  /** Keep the table available to screen readers only. */
  hidden?: boolean;
}

export function ChartTable({ caption, columns, rows, hidden = false }: ChartTableProps) {
  const table = (
    <table className="w-full text-left text-sm">
      <caption className="sr-only">{caption}</caption>
      <thead><tr>{columns.map((column) => <th key={column} scope="col" className="border-b px-2 py-1.5 font-semibold">{column}</th>)}</tr></thead>
      <tbody>
        {rows.map((row) => (
          <tr key={row[0]} className="border-b last:border-0">
            {row.map((cell, index) => index === 0
              ? <th key={index} scope="row" className="px-2 py-1.5 font-normal">{cell}</th>
              : <td key={index} className="px-2 py-1.5">{cell}</td>)}
          </tr>
        ))}
      </tbody>
    </table>
  );
  if (hidden) return <div className="sr-only">{table}</div>;
  return (
    <details className="mt-3 text-sm">
      <summary className="w-fit cursor-pointer font-medium text-primary">View as table</summary>
      <div className="mt-2 max-h-72 overflow-auto" tabIndex={0} role="group" aria-label={caption}>{table}</div>
    </details>
  );
}
