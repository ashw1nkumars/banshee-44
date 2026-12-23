import { describe, expect, it } from "vitest";
import { assetUrl } from "./load";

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
