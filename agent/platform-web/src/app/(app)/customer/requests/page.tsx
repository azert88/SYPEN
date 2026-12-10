"use client";
import { MyRequests } from "@/components/Requests";
import { PageTitle } from "@/components/ui";
import { tr } from "@/lib/i18n";

export default function RequestsPage() {
  return (
    <>
      <PageTitle title={tr("Requests to STEG")} sub={tr("Write to STEG about your home: a meter, a bill, a cut, a new installation. A STEG operator answers here; every request is in the audit trail.")} />
      <MyRequests />
    </>
  );
}
