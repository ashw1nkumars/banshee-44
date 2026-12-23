import { describe, expect, it } from "vitest";
import { assetUrl, progressFraction } from "./load";

describe("assetUrl", () => {
  it("resolves against the site root", () => {
    expect(assetUrl("model/meta.json", "/")).toBe("/model/meta.json");
  });
  it("resolves under a sub-path", () => {
    expect(assetUrl("cmudict.dict", "/banshee-44/")).toBe("/banshee-44/cmudict.dict");
    expect(assetUrl("model/encoder.onnx", "/banshee-44/")).toBe("/banshee-44/model/encoder.onnx");
  });
  it("tolerates a base without a trailing slash or a path with a leading one", () => {
    expect(assetUrl("/model/meta.json", "/banshee-44")).toBe("/banshee-44/model/meta.json");
  });
});

describe("progressFraction", () => {
  it("is the loaded share of the announced size", () => {
    expect(progressFraction(25, 100)).toBe(0.25);
  });
  it("is zero before any size is known and never above one", () => {
    expect(progressFraction(0, 0)).toBe(0);
    expect(progressFraction(120, 100)).toBe(1);
  });
});
