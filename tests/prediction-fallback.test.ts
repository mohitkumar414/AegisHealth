import test, { afterEach } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { createRequire } from "node:module";
import ts from "typescript";

import type * as PredictionFallbackModule from "../src/lib/prediction-fallback";

const require = createRequire(import.meta.url);
const originalFetch = globalThis.fetch;

function runCompiledCommonJs(
  code: string,
  customRequire: (specifier: string) => unknown,
  extraGlobals: Record<string, unknown> = {}
) {
  const exportsObj: Record<string, unknown> = {};
  const moduleObj = { exports: exportsObj };
  const wrapper = `(function(exports, module, require, process, console, fetch) {\n${code}\n})`;
  const fn = vm.runInThisContext(wrapper) as (
    exports: Record<string, unknown>,
    module: { exports: Record<string, unknown> },
    require: (specifier: string) => unknown,
    process: NodeJS.Process,
    console: Console,
    fetch: typeof globalThis.fetch
  ) => void;

  fn(
    exportsObj,
    moduleObj,
    customRequire,
    (extraGlobals.process as NodeJS.Process) ?? process,
    (extraGlobals.console as Console) ?? console,
    (extraGlobals.fetch as typeof globalThis.fetch) ?? globalThis.fetch
  );

  return moduleObj.exports;
}

function loadFallbackModule(): typeof PredictionFallbackModule {
  const fallbackPath = path.resolve(process.cwd(), "src/lib/prediction-fallback.ts");
  const compiledFallback = ts.transpileModule(fs.readFileSync(fallbackPath, "utf8"), {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2020,
      esModuleInterop: true,
    },
  }).outputText;

  return runCompiledCommonJs(compiledFallback, require) as typeof PredictionFallbackModule;
}

const {
  PREDICTION_UNAVAILABLE_MESSAGE,
  getValidPredictions,
  isBackendPredictionUnavailable,
  parseClientPredictionResponse,
} = loadFallbackModule();

afterEach(() => {
  globalThis.fetch = originalFetch;
});

interface MockRouteOptions {
  sessionEmail?: string | null;
  hasPatientProfile?: boolean;
}

function loadPredictRoute(options: MockRouteOptions = {}) {
  const { sessionEmail = "patient@example.com", hasPatientProfile = true } = options;
  const createdPredictions: unknown[] = [];

  const routePath = path.resolve(process.cwd(), "src/app/api/predict/route.ts");
  const routeSource = fs.readFileSync(routePath, "utf8");
  const compiledRoute = ts.transpileModule(routeSource, {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2020,
      esModuleInterop: true,
    },
  }).outputText;

  const mocks: Record<string, unknown> = {
    "next/server": {
      NextRequest: class {},
      NextResponse: {
        json(body: unknown, init?: { status?: number }) {
          return {
            status: init?.status ?? 200,
            ok: (init?.status ?? 200) >= 200 && (init?.status ?? 200) < 300,
            async json() {
              return body;
            },
          };
        },
      },
    },
    "@/lib/auth": {
      auth: async () => (sessionEmail ? { user: { email: sessionEmail } } : null),
    },
    "@/lib/db": {
      db: {
        user: {
          findUnique: async () =>
            hasPatientProfile
              ? { id: "user-1", patientProfile: { id: "patient-1" } }
              : { id: "user-1", patientProfile: null },
        },
        disease: {
          findFirst: async () => null,
        },
        prediction: {
          create: async (args: unknown) => {
            createdPredictions.push(args);
            return { id: "pred-log-1" };
          },
        },
      },
    },
    "@/lib/prediction-fallback": loadFallbackModule(),
  };

  const customRequire = (specifier: string) => {
    if (specifier in mocks) {
      return mocks[specifier];
    }
    return require(specifier);
  };

  const routeExports = runCompiledCommonJs(compiledRoute, customRequire, {
    fetch: (...args: Parameters<typeof fetch>) => globalThis.fetch(...args),
  });

  return {
    POST: (routeExports as { POST: (req: unknown) => Promise<{ status: number; json: () => Promise<Record<string, unknown>> }> }).POST,
    createdPredictions,
  };
}

test("getValidPredictions filters invalid and empty entries without fabrication", () => {
  assert.deepEqual(getValidPredictions(null), []);
  assert.deepEqual(getValidPredictions([]), []);
  assert.deepEqual(getValidPredictions([null, {}, { disease: "" }, { disease: "   " }]), []);

  const valid = getValidPredictions([
    { disease: "" },
    { disease: "Migraine", confidence: 0.85 },
  ]);
  assert.equal(valid.length, 1);
  assert.equal(valid[0].disease, "Migraine");
});

test("isBackendPredictionUnavailable detects unavailable, failed, and empty states", () => {
  assert.equal(isBackendPredictionUnavailable(null), true);
  assert.equal(
    isBackendPredictionUnavailable({
      success: false,
      follow_up_required: true,
      follow_up_question: null,
      predictions: [],
      model_used: "Unavailable",
    }),
    true
  );
  assert.equal(
    isBackendPredictionUnavailable({
      success: true,
      follow_up_required: false,
      predictions: [{ disease: "Migraine" }],
      model_used: "Unavailable",
    }),
    true
  );
  assert.equal(
    isBackendPredictionUnavailable({
      success: true,
      follow_up_required: false,
      predictions: [],
      model_used: "AI",
    }),
    true
  );
  assert.equal(
    isBackendPredictionUnavailable({
      success: true,
      follow_up_required: true,
      follow_up_question: "   ",
      predictions: [],
      model_used: "AI",
    }),
    true
  );
  assert.equal(
    isBackendPredictionUnavailable({
      success: true,
      follow_up_required: true,
      follow_up_question: "How long have you had a fever?",
      predictions: [],
      model_used: "AI",
    }),
    false
  );
  assert.equal(
    isBackendPredictionUnavailable({
      success: true,
      follow_up_required: false,
      predictions: [{ disease: "Common Cold", confidence: 0.72 }],
      model_used: "AI",
    }),
    false
  );
});

test("parseClientPredictionResponse returns friendly fallback for unavailable, empty, or failed API responses", () => {
  const cases: Array<{ ok: boolean; data: unknown }> = [
    { ok: false, data: { error: "Upstream error" } },
    { ok: false, data: null },
    { ok: true, data: { success: false, model_used: "Unavailable", predictions: [] } },
    { ok: true, data: { success: true, model_used: "Unavailable", aiResults: { predictions: [{ disease: "Flu" }] } } },
    { ok: true, data: { success: true, aiResults: { model_used: "Unavailable", predictions: [{ disease: "Flu" }] } } },
    { ok: true, data: { success: true, predictions: [] } },
    { ok: true, data: { success: true, aiResults: { model_used: "AI", predictions: [] } } },
    { ok: true, data: { success: true, follow_up_required: true, follow_up_question: null } },
  ];

  for (const testCase of cases) {
    const outcome = parseClientPredictionResponse(testCase.ok, testCase.data);
    assert.equal(outcome.status, "unavailable");
    assert.equal(outcome.message, PREDICTION_UNAVAILABLE_MESSAGE);
  }
});

test("parseClientPredictionResponse passes through valid follow-up and valid predictions", () => {
  const followUp = parseClientPredictionResponse(true, {
    success: true,
    follow_up_required: true,
    follow_up_question: "Do you also have a sore throat?",
    predictions: {},
  });
  assert.deepEqual(followUp, {
    status: "follow_up",
    followUpQuestion: "Do you also have a sore throat?",
  });

  const valid = parseClientPredictionResponse(true, {
    success: true,
    predictions: {
      random_forest: { prognosis: "Migraine", confidence: 0.85 },
      xgboost: { prognosis: "Migraine", confidence: 0.85 },
    },
    aiResults: {
      model_used: "AI",
      predictions: [{ disease: "Migraine", confidence: 0.85, severity: "Medium" }],
    },
  });
  assert.equal(valid.status, "success");
  if (valid.status === "success") {
    assert.equal(valid.primaryDisease, "Migraine");
    assert.equal(valid.aiResults.predictions.length, 1);
  }
});

test("POST /api/predict returns 503 unavailable and skips DB logging when backend returns Unavailable", async () => {
  const { POST, createdPredictions } = loadPredictRoute();

  globalThis.fetch = (async () =>
    new Response(
      JSON.stringify({
        success: false,
        follow_up_required: true,
        follow_up_question: null,
        predictions: [],
        disclaimer: "Service unavailable",
        model_used: "Unavailable",
      }),
      { status: 200, headers: { "Content-Type": "application/json" } }
    )) as typeof fetch;

  const res = await POST({
    json: async () => ({ symptoms: ["headache"], symptomsText: "headache since morning" }),
  });
  const body = await res.json();

  assert.equal(res.status, 503);
  assert.equal(body.success, false);
  assert.equal(body.model_used, "Unavailable");
  assert.deepEqual(body.predictions, []);
  assert.equal(body.error, PREDICTION_UNAVAILABLE_MESSAGE);
  assert.equal(createdPredictions.length, 0);
});

test("POST /api/predict prevents empty predictions from succeeding or writing Unknown to DB", async () => {
  const { POST, createdPredictions } = loadPredictRoute();

  globalThis.fetch = (async () =>
    new Response(
      JSON.stringify({
        success: true,
        follow_up_required: false,
        predictions: [],
        model_used: "AI",
      }),
      { status: 200, headers: { "Content-Type": "application/json" } }
    )) as typeof fetch;

  const res = await POST({
    json: async () => ({ symptoms: ["cough"], symptomsText: "dry cough" }),
  });
  const body = await res.json();

  assert.equal(res.status, 503);
  assert.equal(body.success, false);
  assert.deepEqual(body.predictions, []);
  assert.equal(body.error, PREDICTION_UNAVAILABLE_MESSAGE);
  assert.equal(createdPredictions.length, 0);
});

test("POST /api/predict returns friendly unavailable error when FastAPI errors or network fails", async () => {
  const { POST, createdPredictions } = loadPredictRoute();

  globalThis.fetch = (async () => {
    throw new Error("ECONNREFUSED");
  }) as typeof fetch;

  const networkRes = await POST({
    json: async () => ({ symptoms: ["fatigue"], symptomsText: "" }),
  });
  const networkBody = await networkRes.json();

  assert.equal(networkRes.status, 503);
  assert.equal(networkBody.success, false);
  assert.equal(networkBody.error, PREDICTION_UNAVAILABLE_MESSAGE);
  assert.equal(createdPredictions.length, 0);

  globalThis.fetch = (async () => new Response("Bad Gateway", { status: 502 })) as typeof fetch;

  const upstreamRes = await POST({
    json: async () => ({ symptoms: ["fatigue"], symptomsText: "" }),
  });
  const upstreamBody = await upstreamRes.json();

  assert.equal(upstreamRes.status, 503);
  assert.equal(upstreamBody.success, false);
  assert.equal(upstreamBody.error, PREDICTION_UNAVAILABLE_MESSAGE);
  assert.equal(createdPredictions.length, 0);
});

test("POST /api/predict preserves auth check and valid prediction logging", async () => {
  const unauth = loadPredictRoute({ sessionEmail: null });
  const unauthRes = await unauth.POST({ json: async () => ({ symptoms: ["cough"] }) });
  assert.equal(unauthRes.status, 401);

  const { POST, createdPredictions } = loadPredictRoute();
  globalThis.fetch = (async () =>
    new Response(
      JSON.stringify({
        success: true,
        follow_up_required: false,
        model_used: "AI",
        disclaimer: "Informational only.",
        predictions: [
          {
            disease: "Migraine",
            confidence: 0.88,
            severity: "Medium",
            emergency_warning: null,
            specialist: "Neurologist",
            description: "Recurring headache disorder.",
            precautions: ["Rest in a quiet room"],
          },
        ],
      }),
      { status: 200, headers: { "Content-Type": "application/json" } }
    )) as typeof fetch;

  const res = await POST({
    json: async () => ({ symptoms: ["headache"], symptomsText: "throbbing headache" }),
  });
  const body = await res.json();

  assert.equal(res.status, 200);
  assert.equal(body.success, true);
  assert.equal(createdPredictions.length, 1);
  assert.equal(
    ((body.aiResults as { predictions: Array<{ disease: string }> }).predictions)[0].disease,
    "Migraine"
  );
});
