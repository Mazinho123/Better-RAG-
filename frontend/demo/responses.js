const capture = {
  "model": "openai/gpt-oss-120b",
  "examples": [
    {
      "question": "What scale does MIT use for its GPA?",
      "answer": "MIT reports GPA on a five\u2011point scale, where an A is worth five points per unit and a B four points per unit. [Source 1]",
      "status": "confident",
      "path": "fast",
      "calls": 1,
      "evidence": [
        {
          "number": 1,
          "page": 2,
          "text": "MIT REGISTRAR / READING NOTES\nCalculating GPA\nA subject recorded as P contributes neither grade points nor units\nto the GPA calculation. For subjects included in the average, MIT\nweights each letter grade by the subject's units and reports the\nresult on a five-point scale. An A carries five points per unit and\na B carries four."
        }
      ]
    },
    {
      "question": "For B-level work in a first-year fall subject, what appears on the transcript and does it count toward GPA?",
      "answer": "For first\u2011year fall subjects, work that is evaluated at the B level is recorded on the transcript as a \"P\" (Pass) [Source 1]. A \"P\" entry does not contribute any grade points or units to the GPA calculation, so B\u2011level work does not count toward the GPA [Source 2].",
      "status": "confident",
      "path": "fast\u2192agentic (kept agentic)",
      "calls": 5,
      "evidence": [
        {
          "number": 1,
          "page": 1,
          "text": "MIT REGISTRAR / READING NOTES\nFirst-year grading\nA student in the first year takes fall and Independent Activities\nPeriod subjects under Pass/No Record grading. Work evaluated as A, B\nor C earns a P on the transcript. Work below that level earns no\ntranscript entry. Spring subjects use A, B, C or No Record."
        },
        {
          "number": 2,
          "page": 2,
          "text": "MIT REGISTRAR / READING NOTES\nCalculating GPA\nA subject recorded as P contributes neither grade points nor units\nto the GPA calculation. For subjects included in the average, MIT\nweights each letter grade by the subject's units and reports the\nresult on a five-point scale. An A carries five points per unit and\na B carries four."
        }
      ]
    },
    {
      "question": "How much does MIT charge to order an official transcript?",
      "answer": "I can't answer this reliably from the uploaded documents. The closest evidence I found is listed in the sources below, but it does not clearly support an answer.",
      "status": "abstained",
      "path": "fast\u2192agentic (kept agentic)",
      "calls": 5,
      "evidence": [
        {
          "number": 1,
          "page": 1,
          "text": "MIT REGISTRAR / READING NOTES\nFirst-year grading\nA student in the first year takes fall and Independent Activities\nPeriod subjects under Pass/No Record grading. Work evaluated as A, B\nor C earns a P on the transcript. Work below that level earns no\ntranscript entry. Spring subjects use A, B, C or No Record."
        },
        {
          "number": 2,
          "page": 2,
          "text": "MIT REGISTRAR / READING NOTES\nCalculating GPA\nA subject recorded as P contributes neither grade points nor units\nto the GPA calculation. For subjects included in the average, MIT\nweights each letter grade by the subject's units and reports the\nresult on a five-point scale. An A carries five points per unit and\na B carries four."
        }
      ]
    }
  ]
};
