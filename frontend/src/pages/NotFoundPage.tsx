import { Link } from "react-router-dom";
import { Page } from "@/components/layout/Page";
import { EmptyState } from "@/components/shared/States";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";

export function NotFoundPage() {
  return (
    <Page title="Page not found" description="This address does not match any page." filters={false}>
      <Card><EmptyState title="There is nothing here" action={<Button asChild className="mt-2"><Link to="/">Go to Overview</Link></Button>} /></Card>
    </Page>
  );
}
