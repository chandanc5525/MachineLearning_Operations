"""All database work lives here, so endpoints stay short and easy to test."""
from sqlalchemy.orm import Session

from exceptions import TaskNotFoundError
from models import TaskModel
from schemas import TaskCreate, TaskUpdate


def create_task(db: Session, data: TaskCreate) -> TaskModel:
    task = TaskModel(**data.model_dump())
    db.add(task)
    db.commit()
    db.refresh(task)
    return task


def get_task(db: Session, task_id: int) -> TaskModel:
    task = db.get(TaskModel, task_id)
    if task is None:
        raise TaskNotFoundError(task_id)
    return task


def list_tasks(db: Session, done: bool | None, skip: int, limit: int) -> list[TaskModel]:
    query = db.query(TaskModel)
    if done is not None:
        query = query.filter(TaskModel.done == done)
    return query.order_by(TaskModel.id).offset(skip).limit(limit).all()


def update_task(db: Session, task_id: int, data: TaskUpdate) -> TaskModel:
    task = get_task(db, task_id)
    for field, value in data.model_dump(exclude_unset=True).items():
        setattr(task, field, value)
    db.commit()
    db.refresh(task)
    return task


def delete_task(db: Session, task_id: int) -> None:
    db.delete(get_task(db, task_id))
    db.commit()
