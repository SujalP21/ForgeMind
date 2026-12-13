export interface Project {
  id: string;
  prompt: string;
  status: string;
  current_phase: string | null;
  local_url: string | null;
  browser_status: string | null;
  error_message: string | null;
  total_cost_usd: number;
  llm_preflight_result?: { alternatives?: { canonical_id: string }[] };
}

const apiUrl = process.env.NEXT_PUBLIC_API_URL || "/api/v1";

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

export async function request<T>(path: string, token?: string, body?: object): Promise<T> {
  const response = await fetch(apiUrl + path, {
    method: body ? "POST" : "GET",
    cache: "no-store",
    headers: {
      ...(body && { "Content-Type": "application/json" }),
      ...(token && { Authorization: "Bearer " + token }),
    },
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new ApiError(response.status, typeof error.detail === "string" ? error.detail : "Request failed (" + response.status + ")");
  }
  return response.json();
}
