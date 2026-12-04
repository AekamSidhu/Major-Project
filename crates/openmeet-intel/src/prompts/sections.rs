//! Parser for the line-oriented `[[SECTION]]` output of Ask OpenMeet and its
//! refinements (format documented in `docs/INTERNALS.md`; the overlay renders
//! it progressively while it streams).

use openmeet_core::types::AnswerSections;

use super::shared::{list_items, split_sections};

/// Parses (possibly partial or decorated) sectioned output.
///
/// Tolerates code fences, CRLF, Markdown decoration around markers, leading
/// prose and unmarked output (which becomes the answer). Repeated sections
/// are concatenated.
pub fn parse(text: &str) -> AnswerSections {
    let mut out = AnswerSections::default();
    let append = |slot: &mut String, content: &str| {
        if content.is_empty() {
            return;
        }
        if !slot.is_empty() {
            slot.push_str("\n\n");
        }
        slot.push_str(content);
    };
    let append_opt = |slot: &mut Option<String>, content: &str| {
        if content.is_empty() {
            return;
        }
        match slot {
            Some(existing) => {
                existing.push_str("\n\n");
                existing.push_str(content);
            }
            None => *slot = Some(content.to_string()),
        }
    };
    for (name, content) in split_sections(text) {
        match name {
            "STRUCTURE" => out.structure.extend(list_items(&content)),
            "ANSWER" => append(&mut out.answer, &content),
            "KEY_POINTS" => out.key_points.extend(list_items(&content)),
            "EXAMPLE" => append_opt(&mut out.example, &content),
            "FOLLOW_UP" => append_opt(&mut out.follow_up, &content),
            "BASIS" => append_opt(&mut out.basis, &content),
            "CAVEAT" => append_opt(&mut out.caveat, &content),
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompts::shared::CAVEAT_INSUFFICIENT;

    #[test]
    fn parse_full_answer() {
        let text = "[[STRUCTURE]]\n1. Requirements\n2. API\n[[ANSWER]]\nI'd start with requirements.\n\nThen the API.\n[[KEY_POINTS]]\n- Base62 codes\n- Cache hot links\n[[EXAMPLE]]\nbit.ly/abc123\n[[FOLLOW_UP]]\nWhat scale should I assume?\n[[BASIS]]\nSuggested framing: standard design flow.\n[[CAVEAT]]\nContext insufficient — verify before using.";
        let s = parse(text);
        assert_eq!(s.structure, vec!["Requirements", "API"]);
        assert_eq!(s.answer, "I'd start with requirements.\n\nThen the API.");
        assert_eq!(s.key_points, vec!["Base62 codes", "Cache hot links"]);
        assert_eq!(s.example.as_deref(), Some("bit.ly/abc123"));
        assert_eq!(s.follow_up.as_deref(), Some("What scale should I assume?"));
        assert!(s.basis.unwrap().starts_with("Suggested framing"));
        assert_eq!(s.caveat.as_deref(), Some(CAVEAT_INSUFFICIENT));
    }

    #[test]
    fn parse_is_tolerant() {
        let text = "Here you go:\r\n```\r\n[[ANSWER]]\r\nUse a queue.\r\n**[[KEY POINTS]]**\r\n* async\r\n* retries\r\n```\r\n[[CAV";
        let s = parse(text);
        assert_eq!(s.answer, "Use a queue.");
        assert_eq!(s.key_points, vec!["async", "retries"]);
        assert!(s.caveat.is_none());

        let plain = parse("Just say you'd use Postgres.");
        assert_eq!(plain.answer, "Just say you'd use Postgres.");

        let prose_first = parse("Short answer: yes.\n[[KEY_POINTS]]\n- one");
        assert_eq!(prose_first.answer, "Short answer: yes.");
        assert_eq!(prose_first.key_points, vec!["one"]);

        assert_eq!(parse(""), AnswerSections::default());
    }
}
