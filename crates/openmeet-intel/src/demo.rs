//! Scripted demo meetings (spec §74): the complete UX without microphones,
//! accounts or network access. The engine runs its real pipeline on scripted
//! dialogue; [`demo_llm`] answers with scenario-specific, hand-written
//! responses (falling back to the default mock for anything unexpected).

use std::sync::Arc;

use openmeet_core::ipc::DemoScenario;
use openmeet_core::providers::LlmRequest;
use openmeet_core::types::{Mode, RequestKind, SpeakerRole};
use serde_json::json;

use crate::mock::MockLlmProvider;
use crate::prompts::shared::extract_block;

/// One step of a demo script.
#[derive(Debug, Clone, PartialEq)]
pub enum DemoStep {
    /// Someone speaks (streamed as partial transcripts, then a final).
    Say {
        /// Who speaks.
        speaker: SpeakerRole,
        /// What is said.
        text: String,
        /// Pause before this step.
        delay_ms: u64,
    },
    /// The shared screen changes.
    Screen {
        /// What the screen shows.
        description: String,
        /// Text visible on screen.
        visible_text: Option<String>,
        /// "diagram", "code", …
        content_type: Option<String>,
        /// Application showing the content.
        application: Option<String>,
        /// Pause before this step.
        delay_ms: u64,
    },
}

/// Interviewer-mode rate limiter scenario.
pub const RATE_LIMITER: &str = "rate-limiter-interviewer";

/// Available demo scenarios.
pub fn scenarios() -> Vec<DemoScenario> {
    vec![
        DemoScenario {
            id: RATE_LIMITER.into(),
            title: "Rate limiter deep-dive (interviewer)".into(),
            mode: Mode::Interviewer,
            description: "You are the interviewer. OpenMeet listens to the candidate and suggests grounded follow-up questions, tracking topics as you go.".into(),
        },
    ]
}

fn say(speaker: SpeakerRole, text: &str, delay_ms: u64) -> DemoStep {
    DemoStep::Say {
        speaker,
        text: text.to_string(),
        delay_ms,
    }
}

/// The script of a scenario.
pub fn script(scenario_id: &str) -> Option<Vec<DemoStep>> {
    use SpeakerRole::{Remote, User};
    Some(match scenario_id {
        RATE_LIMITER => vec![
            say(User, "Thanks for taking the time today. Let's start with a design question: how would you design a rate limiter for a public API?", 1_200),
            say(Remote, "I'd probably use Redis. Each API key gets a token bucket stored in Redis, and every request runs a small Lua script that refills tokens based on the elapsed time and takes one atomically. If the bucket is empty we return a 429 with a Retry-After header. I'd run the check in the API gateway so every service gets it for free.", 2_500),
            say(User, "What happens if Redis goes down?", 9_000),
            say(Remote, "Good question. For most endpoints I'd fail open and fall back to a local in-memory limiter on each gateway node, so a Redis outage doesn't take the whole API down. For expensive endpoints like bulk exports I'd fail closed instead. And we'd alert on Redis latency and error rates so we notice quickly.", 2_500),
            say(User, "Great. Let's switch to observability. How would you know the limiter is working correctly in production?", 9_000),
            say(Remote, "I'd emit metrics per key and per endpoint: allowed versus throttled requests, Redis script latency, and how often the fallback kicks in. Dashboards in Grafana, plus an alert if the throttle rate jumps suddenly, because that usually means a misconfigured limit rather than abuse.", 2_500),
        ],
        _ => return None,
    })
}

fn followups(items: &[(&str, &str, &str, &str, &str)], extra: &[serde_json::Value]) -> String {
    let mut lines: Vec<String> = extra.iter().map(|v| v.to_string()).collect();
    for (q, cat, reason, prio, trigger) in items {
        lines.push(
            json!({"type": "followup", "question": q, "category": cat, "reason": reason, "priority": prio, "trigger": trigger})
                .to_string(),
        );
    }
    lines.join("\n") + "\n"
}

fn user_of(r: &LlmRequest) -> String {
    r.messages
        .last()
        .map(|m| m.content.clone())
        .unwrap_or_default()
}

fn rate_limiter(r: &LlmRequest) -> Option<String> {
    let user = user_of(r);
    match r.kind {
        RequestKind::InterviewerFollowups => {
            let turn = extract_block(&user, "candidate_answer").unwrap_or_default().to_lowercase();
            if turn.contains("grafana") || turn.contains("throttled") {
                Some(followups(
                    &[
                        ("How would you tell abuse apart from a misconfigured limit using those metrics?", "follow_up", "The candidate said a spike usually means misconfiguration but not how to distinguish the two.", "high", "that usually means a misconfigured limit rather than abuse"),
                        ("What throttle-rate change would page someone, and how would you choose that threshold?", "technical", "Alerting was mentioned without concrete thresholds or ownership.", "normal", "plus an alert if the throttle rate jumps suddenly"),
                        ("How would you trace one customer's 429s back to the exact limit that triggered them?", "technical", "Per-key metrics were described, but not request-level debugging.", "optional", "I'd emit metrics per key and per endpoint"),
                    ],
                    &[json!({"type": "claim", "text": "Monitors allowed vs throttled requests per key and endpoint in Grafana", "kind": "implementation"}), json!({"type": "topic", "name": "Observability", "status": "current"}), json!({"type": "topic", "name": "Security", "status": "pending"})],
                ))
            } else if turn.contains("fail open") || turn.contains("fallback") || turn.contains("fall back") {
                Some(followups(
                    &[
                        ("How would the local fallback limiters stay close to the global limit while Redis is down?", "tradeoff", "Per-node in-memory limits multiply the effective limit by the number of gateway nodes.", "high", "fall back to a local in-memory limiter on each gateway node"),
                        ("How do you decide which endpoints fail closed instead of open?", "tradeoff", "The candidate named exports as fail-closed but not the decision rule.", "normal", "For expensive endpoints like bulk exports I'd fail closed instead"),
                        ("How would you test the failover path before a real Redis outage happens?", "technical", "Failure handling was designed but its verification was not discussed.", "optional", "so a Redis outage doesn't take the whole API down"),
                    ],
                    &[json!({"type": "claim", "text": "Fails open with a per-node in-memory limiter when Redis is unavailable", "kind": "decision"}), json!({"type": "gap", "text": "Effective limit during fallback is not bounded"}), json!({"type": "topic", "name": "Reliability & failure handling", "status": "current"})],
                ))
            } else if turn.contains("redis") {
                Some(followups(
                    &[
                        ("What consistency guarantees do you need when several gateway nodes update the same bucket?", "tradeoff", "Atomic Lua updates were described, but not consistency across nodes or replicas.", "high", "every request runs a small Lua script that refills tokens based on the elapsed time and takes one atomically"),
                        ("How would this behave across multiple regions?", "system_design", "A single Redis implies one region; cross-region latency and global limits were not covered.", "normal", "Each API key gets a token bucket stored in Redis"),
                        ("What happens when Redis becomes unavailable?", "technical", "Redis sits on every request path, but failure handling wasn't mentioned.", "high", "I'd probably use Redis."),
                    ],
                    &[json!({"type": "claim", "text": "Token bucket per API key in Redis, updated atomically by a Lua script", "kind": "implementation"}), json!({"type": "claim", "text": "Limit enforced in the API gateway", "kind": "decision"}), json!({"type": "gap", "text": "No multi-region or failure behaviour described"}), json!({"type": "topic", "name": "System design", "status": "current"})],
                ))
            } else {
                None
            }
        }
        RequestKind::Summary => Some(
            json!({
                "overview": "Design discussion of a rate limiter for a public API. The candidate proposed per-key token buckets in Redis, enforced at the API gateway, then covered failure handling and observability.",
                "keyTopics": ["Rate limiting design", "Reliability & failure handling", "Observability"],
                "questionsAsked": ["How would you design a rate limiter for a public API?", "What happens if Redis goes down?", "How would you know the limiter is working correctly in production?"],
                "answers": ["Token bucket per API key in Redis, updated atomically with a Lua script; 429 with Retry-After; enforced in the API gateway.", "Fail open with a local in-memory limiter for most endpoints, fail closed for expensive ones; alert on Redis latency and errors.", "Per-key and per-endpoint metrics (allowed vs throttled, script latency, fallback rate) in Grafana with alerts on sudden throttle-rate changes."],
                "decisions": ["Enforce limits in the API gateway", "Fail open by default, fail closed for expensive endpoints"],
                "actionItems": [],
                "openQuestions": ["How is the effective limit bounded while running on local fallback limiters?"],
                "technicalTopics": ["Redis", "Lua", "API gateway", "Grafana"],
                "followUpSuggestions": ["Explore multi-region behaviour", "Ask how the failover path would be tested"],
                "interviewer": {
                    "questionCoverage": ["System design — discussed", "Reliability & failure handling — discussed", "Observability — discussed", "Security — not discussed"],
                    "clarificationAreas": ["Consistency of buckets across gateway nodes", "Effective limits during Redis fallback"],
                    "claimsToVerify": ["Lua script makes refill-and-take atomic", "Throttle-rate spikes usually indicate misconfiguration"],
                    "unexploredTopics": ["Security", "Testing & quality"]
                }
            })
            .to_string(),
        ),
        _ => None,
    }
}

/// Mock LLM preloaded with scenario-specific responses.
pub fn demo_llm(scenario_id: &str) -> MockLlmProvider {
    let responder: crate::mock::Responder = match scenario_id {
        RATE_LIMITER => Arc::new(rate_limiter),
        _ => Arc::new(|_: &LlmRequest| None),
    };
    let m = MockLlmProvider::with_responder(responder);
    // A natural streaming pace for the demo.
    m.set_chunk_delay_ms(28);
    m.set_first_token_latency_ms(350);
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompts::interviewer_followup::{self, FollowupItem, FollowupStreamParser};
    use crate::prompts::{PromptContext, meeting_summary};
    use crate::text::word_count;
    use openmeet_core::providers::{ChatMessage, complete_text};
    use tokio_util::sync::CancellationToken;

    #[test]
    fn scripts_are_well_formed() {
        for s in scenarios() {
            let steps = script(&s.id).expect("script exists");
            assert!((6..=12).contains(&steps.len()), "{}", s.id);
            for step in &steps {
                if let DemoStep::Say {
                    speaker,
                    text,
                    delay_ms,
                } = step
                {
                    assert!((1_000..=10_000).contains(delay_ms));
                    if *speaker == SpeakerRole::Remote {
                        assert!(
                            word_count(text) >= 25,
                            "candidate turns must trigger follow-ups: {text}"
                        );
                    }
                }
            }
        }
        assert!(script("nope").is_none());
    }

    fn request(kind: RequestKind, system: String, user: String) -> LlmRequest {
        LlmRequest {
            request_id: "r".into(),
            kind,
            system,
            messages: vec![ChatMessage::user(user)],
            max_output_tokens: 1000,
            temperature: None,
            json_output: false,
            latency_sensitive: true,
        }
    }

    #[tokio::test]
    async fn rate_limiter_followups_match_the_spec_example() {
        let m = demo_llm(RATE_LIMITER);
        m.set_chunk_delay_ms(0);
        m.set_first_token_latency_ms(0);
        let Some(DemoStep::Say { text, .. }) = script(RATE_LIMITER).unwrap().get(1).cloned() else {
            panic!()
        };
        let ctx = PromptContext {
            mode: Mode::Interviewer,
            ..Default::default()
        };
        let p = interviewer_followup::build(&ctx, &text, &[], 4, 3000);
        let out = complete_text(
            &m,
            request(RequestKind::InterviewerFollowups, p.system, p.user),
            CancellationToken::new(),
        )
        .await
        .unwrap();
        let mut parser = FollowupStreamParser::new();
        let mut items = parser.push(&out);
        items.extend(parser.finish());
        let qs: Vec<String> = items
            .iter()
            .filter_map(|i| match i {
                FollowupItem::Followup { question, .. } => Some(question.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(qs.len(), 3);
        assert!(qs.iter().any(|q| q.contains("consistency")));
        assert!(qs.iter().any(|q| q.contains("multiple regions")));
        assert!(qs.iter().any(|q| q.contains("Redis becomes unavailable")));
    }

    #[tokio::test]
    async fn demo_summaries_parse() {
        for id in [RATE_LIMITER] {
            let m = demo_llm(id);
            m.set_chunk_delay_ms(0);
            m.set_first_token_latency_ms(0);
            let mode = scenarios().into_iter().find(|s| s.id == id).unwrap().mode;
            let input = meeting_summary::SummaryInput {
                mode,
                title: "Demo",
                long_term_summary: "",
                transcript: &[],
                questions: &[],
                answers: &[],
                followups: &[],
                topics: &[],
                claims: &[],
                observations: &[],
                action_items: &[],
            };
            let p = meeting_summary::build(&input, 2000);
            let out = complete_text(
                &m,
                request(RequestKind::Summary, p.system, p.user),
                CancellationToken::new(),
            )
            .await
            .unwrap();
            let s = meeting_summary::parse(&out, "m", mode, "demo").expect(id);
            assert!(!s.overview.is_empty());
            assert_eq!(s.interviewer.is_some(), mode == Mode::Interviewer);
        }
    }
}
