import sqlite3
import tempfile
import unittest
from pathlib import Path

from finance_notebook.database import (
    BLACK_SCHOLES_THEORY_TOPIC,
    INITIAL_TOPICS,
    create_topic,
    delete_chat_entry,
    delete_topic,
    get_history,
    get_topic_path,
    initialize_database,
    list_topics,
    save_chat_entry,
)


class DatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test.sqlite3"
        initialize_database(self.db_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_initial_topics_are_created_only_once(self) -> None:
        initialize_database(self.db_path)
        root_topics = [
            topic for topic in list_topics(self.db_path) if topic.parent_id is None
        ]
        self.assertEqual(
            [topic.name for topic in root_topics],
            list(INITIAL_TOPICS),
        )

    def test_black_scholes_theory_topic_is_added_once(self) -> None:
        topics = list_topics(self.db_path)
        black_scholes = next(
            topic for topic in topics if topic.name == "Black-Scholes Model"
        )
        theory_topics = [
            topic
            for topic in topics
            if topic.name == BLACK_SCHOLES_THEORY_TOPIC
            and topic.parent_id == black_scholes.id
        ]

        self.assertEqual(len(theory_topics), 1)
        self.assertEqual(
            [topic.name for topic in get_topic_path(theory_topics[0].id, self.db_path)],
            ["Black-Scholes Model", BLACK_SCHOLES_THEORY_TOPIC],
        )

        self.assertTrue(delete_topic(theory_topics[0].id, self.db_path))
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                "DELETE FROM app_metadata WHERE key = 'black_scholes_theory_seeded'"
            )
        initialize_database(self.db_path)
        self.assertEqual(
            sum(
                topic.name == BLACK_SCHOLES_THEORY_TOPIC
                and topic.parent_id == black_scholes.id
                for topic in list_topics(self.db_path)
            ),
            1,
        )

    def test_deleted_theory_topic_is_not_recreated(self) -> None:
        theory = next(
            topic
            for topic in list_topics(self.db_path)
            if topic.name == BLACK_SCHOLES_THEORY_TOPIC
        )
        self.assertTrue(delete_topic(theory.id, self.db_path))

        initialize_database(self.db_path)

        self.assertNotIn(theory.id, [topic.id for topic in list_topics(self.db_path)])

    def test_nested_topics_and_chat_history_are_topic_specific(self) -> None:
        root = list_topics(self.db_path)[0]
        child = create_topic("Ordinary least squares", root.id, self.db_path)
        grandchild = create_topic("Assumptions", child.id, self.db_path)
        other_root = list_topics(self.db_path)[1]

        self.assertEqual(
            [topic.name for topic in get_topic_path(grandchild.id, self.db_path)],
            [root.name, child.name, grandchild.name],
        )

        entry = save_chat_entry(
            topic_id=child.id,
            question="What is the estimator?",
            answer="A placeholder answer.",
            model="gpt-4.1-mini",
            input_tokens=12,
            output_tokens=8,
            db_path=self.db_path,
        )
        self.assertEqual(
            [item.id for item in get_history(child.id, db_path=self.db_path)],
            [entry.id],
        )
        self.assertEqual(get_history(other_root.id, db_path=self.db_path), [])

    def test_history_delete_is_scoped_to_its_topic(self) -> None:
        topic = list_topics(self.db_path)[0]
        entry = save_chat_entry(
            topic_id=topic.id,
            question="A question",
            answer="An answer",
            model="gpt-4.1",
            input_tokens=2,
            output_tokens=3,
            db_path=self.db_path,
        )

        self.assertFalse(delete_chat_entry(entry.id, topic.id + 1, self.db_path))
        self.assertTrue(delete_chat_entry(entry.id, topic.id, self.db_path))
        self.assertEqual(get_history(topic.id, db_path=self.db_path), [])

    def test_empty_topic_names_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            create_topic("   ", None, self.db_path)

    def test_deleting_topic_cascades_to_nested_topics_and_history(self) -> None:
        root = list_topics(self.db_path)[0]
        child = create_topic("Regression methods", root.id, self.db_path)
        save_chat_entry(
            topic_id=child.id,
            question="A question",
            answer="An answer",
            model="gpt-4o-mini",
            input_tokens=2,
            output_tokens=3,
            db_path=self.db_path,
        )

        self.assertTrue(delete_topic(root.id, self.db_path))
        self.assertNotIn(root.id, [topic.id for topic in list_topics(self.db_path)])
        self.assertNotIn(child.id, [topic.id for topic in list_topics(self.db_path)])
        self.assertEqual(get_history(child.id, db_path=self.db_path), [])

    def test_deleted_topics_are_not_seeded_again(self) -> None:
        for topic in list_topics(self.db_path):
            if topic.parent_id is not None:
                continue
            self.assertTrue(delete_topic(topic.id, self.db_path))

        initialize_database(self.db_path)
        self.assertEqual(list_topics(self.db_path), [])


if __name__ == "__main__":
    unittest.main()
