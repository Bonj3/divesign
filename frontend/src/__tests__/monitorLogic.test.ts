import { describe, expect, it } from "vitest";
import { formatGestureLabel, formatStatusBadge } from "../utils/labels";
import { formatConfidence, formatDurationSeconds, formatTimeFromUnix } from "../utils/format";
import { createFrameGate } from "../hooks/monitorController";

describe("Indonesian gesture label and status formatting", () => {
  it("maps canonical priority and CADDY gesture classes to Indonesian display text", () => {
    expect(formatGestureLabel("out_of_air")).toBe("Kehabisan udara");
    expect(formatGestureLabel("danger")).toBe("Bahaya");
    expect(formatGestureLabel("up")).toBe("Naik");
    expect(formatGestureLabel("end_comm")).toBe("OK (Baik)");
    expect(formatGestureLabel("photo")).toBe("Ambil foto");
  });

  it("distinguishes null no_hand from unknown_gesture and title-cases custom slugs", () => {
    expect(formatGestureLabel(null, "no_hand")).toBe("—");
    expect(formatGestureLabel(null, "unknown_gesture")).toBe("Tidak dikenal");
    expect(formatGestureLabel("buddy_check")).toBe("Buddy Check");
  });

  it("produces distinct badge descriptors for all four detection states", () => {
    expect(formatStatusBadge("priority_alert").tone).toBe("priority");
    expect(formatStatusBadge("normal_gesture").text).toBe("Isyarat normal");
    expect(formatStatusBadge("no_hand").text).toBe("Tangan tidak ditemukan");
    expect(formatStatusBadge("unknown_gesture").text).toBe("Tidak dikenal");
  });
});

describe("Safe numeric and time formatters", () => {
  it("never produces NaN% when confidence is null or undefined", () => {
    expect(formatConfidence(null)).toBe("—");
    expect(formatConfidence(undefined)).toBe("—");
    expect(formatConfidence(0.914)).toBe("91%");
  });

  it("formats elapsed durations and unix timestamps cleanly", () => {
    expect(formatDurationSeconds(156)).toBe("02:36");
    expect(formatDurationSeconds(-5)).toBe("00:00");
    expect(formatTimeFromUnix(1_700_000_000)).toMatch(/^\d{2}:\d{2}:\d{2}$/);
  });
});

describe("Single-flight frame gate and stop cancellation guard", () => {
  it("prevents overlapping frame requests and discards stale responses after stop", async () => {
    const gate = createFrameGate();
    let resolveFirst: ((val: string) => void) | undefined;
    const firstPromise = new Promise<string>((res) => {
      resolveFirst = res;
    });

    const delivered: string[] = [];
    const firstRun = gate.dispatch(() => firstPromise, (val) => delivered.push(val));

    // Second concurrent call while first is in-flight must be skipped immediately
    let secondCalled = false;
    const secondRun = await gate.dispatch(
      async () => {
        secondCalled = true;
        return "second";
      },
      (val) => delivered.push(val),
    );
    expect(secondCalled).toBe(false);
    expect(secondRun).toBe(false);

    // Stopping monitoring invalidates in-flight response delivery
    gate.invalidate();
    resolveFirst?.("stale-first");
    await firstRun;
    expect(delivered).toEqual([]);

    // Fresh dispatch after stop works again
    const thirdRun = await gate.dispatch(
      async () => "fresh-third",
      (val) => delivered.push(val),
    );
    expect(thirdRun).toBe(true);
    expect(delivered).toEqual(["fresh-third"]);
  });

  it("does not clear newer epoch inFlight lock when stale request settles", async () => {
    const gate = createFrameGate();
    let resolveStale: ((val: string) => void) | undefined;
    let resolveActive: ((val: string) => void) | undefined;

    const staleRun = gate.dispatch(
      () => new Promise<string>((r) => { resolveStale = r; }),
      () => {},
    );

    gate.invalidate();

    const activeRun = gate.dispatch(
      () => new Promise<string>((r) => { resolveActive = r; }),
      () => {},
    );

    // Stale epoch settles while active epoch is still pending
    resolveStale?.("old");
    await staleRun;

    // Active epoch MUST still be locked so overlapping request is rejected
    expect(gate.isBusy()).toBe(true);
    let overlappingStarted = false;
    const overlapResult = await gate.dispatch(
      async () => {
        overlappingStarted = true;
        return "overlap";
      },
      () => {},
    );
    expect(overlappingStarted).toBe(false);
    expect(overlapResult).toBe(false);

    resolveActive?.("new");
    await activeRun;
    expect(gate.isBusy()).toBe(false);
  });
});
