// Profile & context: what the user tells OpenMeet so suggestions never have
// to invent facts (spec §17, §29, §30). Saved automatically while typing.

import { TextAreaSetting } from "../../components/fields";
import { saveSettings } from "../../components/save";
import { useSettings } from "../../components/useSettings";
import { Banner, PageHeader, Section } from "../../ui";

function topicCount(text: string): string {
  const n = text.split("\n").filter((l) => l.trim()).length;
  return n === 1 ? "1 topic" : `${n} topics`;
}

export function ProfileSection() {
  const p = useSettings().profile;
  return (
    <>
      <PageHeader
        title="Profile & context"
        description="Stored only on this device and sent to your AI provider as part of each request."
      />
      <Banner tone="accent" title="Suggestions use only what you provide">
        Follow-up questions and Ask OpenMeet use what you write here and what was said in the
        interview. OpenMeet never scores candidates or makes hiring recommendations.
      </Banner>
      <Section title="Interview context">
        <TextAreaSetting
          label="Role, job description or agenda"
          description="The position you're hiring for, or the interview's agenda."
          value={p.roleContext}
          maxLength={10000}
          rows={6}
          onCommit={(v) =>
            saveSettings((d) => {
              d.profile.roleContext = v;
            })
          }
        />
        <TextAreaSetting
          label="Custom instructions"
          description="Standing preferences for every suggestion, e.g. “Prefer Go examples” or “Ask about trade-offs”."
          value={p.customInstructions}
          maxLength={4000}
          rows={4}
          onCommit={(v) =>
            saveSettings((d) => {
              d.profile.customInstructions = v;
            })
          }
        />
      </Section>
      <Section title="Interview plan">
        <TextAreaSetting
          label="Planned topics"
          description="One per line. They appear in the overlay's topic tracker, and uncovered ones are suggested as the next area."
          value={p.plannedTopics}
          maxLength={4000}
          rows={6}
          placeholder={"System design\nConcurrency\nTesting strategy\nTeam collaboration"}
          footer={topicCount(p.plannedTopics)}
          onCommit={(v) =>
            saveSettings((d) => {
              d.profile.plannedTopics = v;
            })
          }
        />
      </Section>
    </>
  );
}
