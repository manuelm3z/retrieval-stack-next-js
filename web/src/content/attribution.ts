const COMMIT_SHA = "038bada18562e9fbc3485306c97cfda058c8496e";

const MIT_LICENSE_TEXT = `MIT License

Copyright (c) 2025 Vercel, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.`;

export const nextjsAttribution = {
  sourceName: "Next.js documentation",
  repositoryUrl: "https://github.com/vercel/next.js",
  sourceUrl: `https://github.com/vercel/next.js/tree/${COMMIT_SHA}/docs`,
  licenseName: "MIT License",
  licenseUrl: `https://github.com/vercel/next.js/blob/${COMMIT_SHA}/license.md`,
  commitSha: COMMIT_SHA,
  copyrightNotice: "Copyright (c) 2025 Vercel, Inc.",
  licenseText: MIT_LICENSE_TEXT,
  en: {
    visibleNotice:
      "Documentation excerpts and derived retrieval artifacts are based on the Next.js documentation from vercel/next.js at commit 038bada. Copyright (c) 2025 Vercel, Inc. Licensed under the MIT License. Excerpts were chunked and indexed for this demo.",
  },
  es: {
    visibleNotice:
      "Los fragmentos de documentación y los artefactos de recuperación derivados se basan en la documentación de Next.js de vercel/next.js en el commit 038bada. Copyright (c) 2025 Vercel, Inc. Licenciado bajo la licencia MIT. Los fragmentos se dividieron e indexaron para esta demo.",
  },
} as const;

export type NextjsAttribution = typeof nextjsAttribution;
