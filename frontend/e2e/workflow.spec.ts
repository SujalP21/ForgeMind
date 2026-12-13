import { expect, test, APIRequestContext } from "@playwright/test";
import { randomUUID } from "node:crypto";
import { execFileSync } from "node:child_process";
import path from "node:path";

async function projectFor(request: APIRequestContext, body: object) {
  const account = await request.post("/api/v1/auth/register", {
    data: {email: randomUUID() + "@example.org", password: randomUUID()},
  });
  expect(account.status()).toBe(201);
  const { access_token: token } = await account.json();
  const headers = {Authorization: "Bearer " + token};
  const response = await request.post("/api/v1/projects", {headers, data: body});
  expect(response.status()).toBe(201);
  const {id} = await response.json();
  const url = "/api/v1/projects/" + id;
  async function read() {
    const response = await request.get(url, {headers});
    expect(response.status()).toBe(200);
    return response.json();
  }
  return {url, id, headers, token, read};
}

test("two viewers leave approval pending and an offline reviewer blocks delivery", async ({ page, request }) => {
  const project = await projectFor(request, {
    prompt: "Generate a reading list (reviewer offline fixture)",
    routing_mode: "user_selected", llm_model: "unavailable-fixture-model",
  });
  await expect.poll(async () => (await project.read()).status).toBe("WAITING_FOR_LLM_APPROVAL");
  await page.goto("/");
  const phases = await page.evaluate(async ({id, token}) => {
    const observe = () => new Promise<string>((resolve, reject) => {
      const ws = new WebSocket("ws://127.0.0.1:8000/ws/projects/" + id + "/stream?token=" + encodeURIComponent(token));
      ws.onmessage = event => { ws.close(); resolve(JSON.parse(event.data).data.current_phase); };
      ws.onerror = () => reject(new Error("Project stream failed"));
    });
    return Promise.all([observe(), observe()]);
  }, {id: project.id, token: project.token});
  expect(phases).toEqual(["WAITING_FOR_LLM_APPROVAL", "WAITING_FOR_LLM_APPROVAL"]);
  const waiting = await project.read();
  expect(waiting.tasks).toHaveLength(0);
  const approval = await request.post(project.url + "/llm-approval", {
    headers: project.headers, data: {approved: true, selected_alternative: "openai/gpt-4o-mini"},
  });
  expect(approval.status()).toBe(200);
  await expect.poll(async () => (await project.read()).status, {timeout: 70_000}).toBe("NEEDS_REVIEW");
  const halted = await project.read();
  expect(halted.llm_model).toBe("gpt-4o-mini");
  expect(halted.tasks.some((t: {task_type:string;status:string}) => t.task_type === "SECURITY_REVIEW" && t.status === "FAILED")).toBe(true);
  expect(halted.tasks.some((t: {task_type:string}) => ["TEST_RUN", "GIT_COMMIT", "DEPLOY"].includes(t.task_type))).toBe(false);
});

test("an accepted project survives an API restart mid-planning", async ({ request }) => {
  const project = await projectFor(request, {prompt: "Build a frontend-only reading list (restart fixture)"});
  const compose = ["compose", "-f", path.resolve(__dirname, "../../backend/tests/e2e/compose.yml")];
  const marker = "/tmp/projects/" + project.id + "/restart-fixture";
  await expect(() => execFileSync("docker", [...compose, "exec", "-T", "api", "test", "-f", marker],
    {stdio: "ignore"})).toPass({timeout: 15_000});
  execFileSync("docker", [...compose, "restart", "-t", "1", "api"], {timeout: 30_000});
  await expect(async () => {
    const done = await project.read();
    expect(done.status, done.error_message || done.current_phase).toBe("COMPLETE");
    expect(done.browser_status).toBe("PASSED");
    expect(done.tasks.some((t: {status:string}) => t.status === "RUNNING")).toBe(false);
  }).toPass({timeout: 140_000, intervals: [1000, 3000]});
});
