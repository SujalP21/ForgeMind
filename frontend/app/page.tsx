"use client";
import { FormEvent, useCallback, useEffect, useState } from "react";
import { ApiError, Project, request } from "../lib/api";
import { ProjectCard } from "../components/ProjectCard";

import { setSessionToken, useSessionToken } from "../lib/session";

const field = "w-full rounded-lg border border-border bg-background px-4 py-3";
const button = "rounded-lg bg-primary px-5 py-3 font-semibold disabled:opacity-50";

export default function HomePage() {
  const session = useSessionToken();
  const token = session ?? "";
  const ready = session !== null;
  const [register, setRegister] = useState(false);
  const [prompt, setPrompt] = useState("");
  const [projects, setProjects] = useState<Project[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [loadError, setLoadError] = useState("");
  const [page, setPage] = useState(1);
  const [total, setTotal] = useState(0);
  const [revision, update] = useState(0);
  const refresh = useCallback(() => update(n => n + 1), []);
  const logout = useCallback(() => {
    setSessionToken("");
    setRegister(false);
    setProjects([]);
    setPage(1);
    setTotal(0);
    setError("");
    setLoadError("");
  }, []);
  useEffect(() => {
    if (!token) return;
    let active = true;
    let timer: ReturnType<typeof setTimeout>;
    async function load() {
      try {
        const result = await request<{items: Project[]; total: number}>("/projects?page=" + page, token);
        if (active) { setProjects(result.items); setTotal(result.total); setLoadError(""); }
      } catch (e) {
        if (!active) return;
        if (e instanceof ApiError && e.status === 401) logout();
        else setLoadError(e instanceof Error ? e.message : "Could not load projects");
      } finally {
        if (active) timer = setTimeout(load, 3000);
      }
    }
    load();
    return () => { active = false; clearTimeout(timer); };
  }, [token, page, revision, logout]);
  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const data = new FormData(e.currentTarget);
    setBusy(true); setError("");
    try {
      if (!token) {
        const result = await request<{access_token: string}>("/auth/" + (register ? "register" : "login"), undefined,
          {email: data.get("email"), password: data.get("password")});
        setSessionToken(result.access_token);
      } else {
        const project = await request<Project>("/projects", token, {prompt: prompt.trim()});
        setProjects(list => [project, ...list.filter(item => item.id !== project.id)]);
        setPrompt(""); setPage(1); refresh();
      }
    } catch (e) { setError(e instanceof Error ? e.message : "Request failed"); }
    finally { setBusy(false); }
  }
  return <main className="mx-auto max-w-4xl p-6 md:p-12 space-y-8">
    <header className="flex justify-between items-center border-b border-border pb-6">
      <h1 className="font-semibold tracking-tight text-3xl">ForgeMind</h1>
      {token && <button onClick={logout}>Sign out</button>}
    </header>
    {ready && <form key={token ? "project" : "auth"} className="glass rounded-xl p-6 space-y-5" onSubmit={submit}>
      <h2 className="text-2xl font-semibold">{token ? "New project" : register ? "Create an account" : "Sign in"}</h2>
      {token ? <label className="block">Project requirements
        <textarea className={field + " mt-2 min-h-32"} value={prompt} onChange={e => setPrompt(e.target.value)} required />
      </label> : <>
        <label className="block">Email<input name="email" type="email" autoComplete="email" className={field} required /></label>
        <label className="block">Password<input name="password" type="password" minLength={register ? 8 : 1}
          autoComplete={register ? "new-password" : "current-password"} className={field} required /></label>
      </>}
      {error && <p role="alert">{error}</p>}
      <div className="flex gap-4 items-center">
        <button className={button} disabled={busy || (!!token && !prompt.trim())}>{busy ? "Submitting…" : token ? "Generate application" : register ? "Create account" : "Sign in"}</button>
        {!token && <button type="button" onClick={() => { setRegister(!register); setError(""); }}>{register ? "Use existing account" : "Register"}</button>}
      </div>
    </form>}
    {token && <section className="space-y-4"><h2 className="text-2xl font-semibold">Your projects</h2>
      {loadError && <p role="alert">{loadError}</p>}
      {projects.map(project => <ProjectCard key={project.id} project={project} token={token} refresh={refresh} />)}
      {total > 20 && <nav className="flex gap-4"><button disabled={page === 1} onClick={() => setPage(page - 1)}>Previous</button>
        <button disabled={page * 20 >= total} onClick={() => setPage(page + 1)}>Next</button></nav>}
    </section>}
  </main>;
}
