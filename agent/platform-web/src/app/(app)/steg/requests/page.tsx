"use client";
import { Inbox } from "@/components/Requests";
import { PageTitle } from "@/components/ui";

export default function RequestsPage() {
  return (
    <>
      <PageTitle title="Client requests" sub="What households wrote to STEG. Reply in plain words; the customer sees it in their own space." />
      <Inbox />
    </>
  );
}
