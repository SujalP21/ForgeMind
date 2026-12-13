"use client";
import { useState } from "react";
import { Project, request } from "../lib/api";

export function ProjectCard({ project, token, refresh }: { project: Project; token: string; refresh: () => void }) {
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const [alternative, select] = useState("");
  const llm = project.status === "WAITING_FOR_LLM_APPROVAL";
  const options = project.llm_preflight_result?.alternatives || [];
  const selection = options.some(option => option.canonical_id === alternative) ? alternative : options[0]?.canonical_id;
  async function decide(approved: boolean) {
    setPending(true);
    setError("");
    try {
      await request("/projects/" + project.id + (llm ? "/llm-approval" : "/approval"), token,
        { approved, ...(llm && approved && { selected_alternative: selection }) });
      refresh();
    } catch (e) { setError(e instanceof Error ? e.message : "Could not submit decision"); }
    finally { setPending(false); }
  }
  return <article className="glass-card space-y-3">
    <h3 className="text-xl font-semibold break-words">{project.prompt}</h3>
    <p aria-live="polite">{project.status.replaceAll("_", " ")}</p>
    <p className="text-muted">Model cost · ${project.total_cost_usd.toFixed(4)}</p>
    {project.error_message && <p role="alert">{project.error_message}</p>}
    {project.browser_status && <p>Browser verification · {project.browser_status}</p>}
    {project.browser_status === "PASSED" && project.local_url && /^https?:\/\//.test(project.local_url) &&
      <a className="underline text-secondary" target="_blank" rel="noopener noreferrer" href={project.local_url}>Open verified preview</a>}
    {(llm || project.status === "WAITING_FOR_DEPLOY_APPROVAL") && <div className="flex flex-wrap gap-3">
      {llm && <select aria-label="Alternative model" className="bg-background" value={selection || ""} onChange={e => select(e.target.value)}>
        {options.map(a => <option key={a.canonical_id}>{a.canonical_id}</option>)}
      </select>}
      <button disabled={pending || (llm && !selection)} onClick={() => decide(true)}>Approve {llm ? "model" : "deployment"}</button>
      <button disabled={pending} onClick={() => decide(false)}>Reject</button>
    </div>}
    {error && <p role="alert">{error}</p>}
  </article>;
}
