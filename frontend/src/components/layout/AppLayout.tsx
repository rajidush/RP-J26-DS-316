import { Menu } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Outlet, useLocation } from "react-router-dom";
import { Brand, SidebarContent } from "@/components/layout/Sidebar";
import { ErrorBoundary } from "@/components/shared/ErrorBoundary";
import { ErrorState } from "@/components/shared/States";
import { Button } from "@/components/ui/button";
import { Dialog } from "@/components/ui/dialog";

export function AppLayout() {
  const [menuOpen, setMenuOpen] = useState(false);
  const { pathname } = useLocation();
  const main = useRef<HTMLElement>(null);
  const previous = useRef(pathname);

  // Move keyboard and screen-reader focus to the new page after navigation.
  useEffect(() => {
    if (previous.current === pathname) return;
    previous.current = pathname;
    window.scrollTo(0, 0);
    main.current?.focus({ preventScroll: true });
  }, [pathname]);

  return (
    <div className="min-h-dvh lg:pl-[283px]">
      <a href="#main" className="sr-only z-50 rounded-lg bg-primary px-4 py-2 text-white focus:not-sr-only focus:fixed focus:top-3 focus:left-3">Skip to content</a>
      <aside className="fixed inset-y-0 left-0 hidden w-[283px] overflow-y-auto border-r bg-[#fbfcff] lg:block"><SidebarContent /></aside>
      <div className="sticky top-0 z-30 flex items-center justify-between border-b bg-card px-4 py-2.5 lg:hidden">
        <Brand />
        <Button variant="outline" size="icon" aria-label="Open menu" onClick={() => setMenuOpen(true)}><Menu className="size-5!" /></Button>
      </div>
      <Dialog open={menuOpen} onOpenChange={setMenuOpen} placement="side" title="Menu" description="Go to another page.">
        <SidebarContent onNavigate={() => setMenuOpen(false)} />
      </Dialog>
      <main id="main" ref={main} tabIndex={-1} className="mx-auto max-w-[1500px] outline-none">
        {/* Keyed by address, so that opening another page leaves the error behind. */}
        <ErrorBoundary key={pathname} fallback={(reset) => <div className="p-4 sm:px-5"><ErrorState message="This page could not be displayed." onRetry={reset} /></div>}>
          <Outlet />
        </ErrorBoundary>
      </main>
    </div>
  );
}
