import { useEffect } from "react";
import { PageFilters } from "@/components/layout/PageFilters";

interface PageHeaderProps {
  title: string;
  description: string;
  /** Pages that do not show dated records hide the filters. */
  filters?: boolean;
}

export function PageHeader({ title, description, filters = true }: PageHeaderProps) {
  useEffect(() => { document.title = `${title} · Parent Control`; }, [title]);
  return (
    <header className="flex min-h-[88px] flex-wrap items-center justify-between gap-x-6 gap-y-3 border-b px-4 py-3 sm:px-5">
      <div className="min-w-0">
        <h1 className="text-3xl font-bold tracking-tight">{title}</h1>
        <p className="mt-0.5 text-base">{description}</p>
      </div>
      {filters && <PageFilters />}
    </header>
  );
}
