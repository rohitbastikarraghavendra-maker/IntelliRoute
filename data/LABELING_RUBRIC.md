# Prompt complexity labelling rubric

A label says which kind of model a prompt needs, not how long the prompt is.

## low
A small local model (about 3B parameters) would answer this correctly in one step.
- Facts, definitions, simple conversions, simple arithmetic
- Greetings and small talk
- One-word or one-phrase translations
- Spelling, synonyms, one-line rewrites
- Yes/no questions with a well-known answer

A long, chatty prompt is still low when the actual question is simple.

## medium
Needs explanation, moderate reasoning, or a standard, bounded piece of work.
- Explain a concept in some depth
- Compare two or three things
- Summarise or paraphrase a passage
- Write an email, letter, post, short story or poem
- A single function, script or SQL query
- A step-by-step how-to, or a plan for a common task

## high
Needs deep multi-step reasoning, real expertise, or a large or complex piece of work.
- Design a system or architecture, especially under scale constraints (users, requests, data volume)
- Build complete applications, platforms or end-to-end systems
- Proofs and derivations
- Research-level or multi-dimensional analysis, strategy or policy
- Optimisation problems
- Debugging complex systems
- Code with many constraints

A short prompt is still high when the task is big, for example: "Build a complete e-commerce platform".
